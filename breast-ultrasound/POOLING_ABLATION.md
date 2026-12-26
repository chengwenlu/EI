# MC3-18 上的两项改造与消融设计

本轮研究的问题是，在已有的 16 帧里，怎样保留相对周围组织有辨识度的局部信息，又避免相似切面仅因持续时间长而主导分类。选用 MC3-18 是因为其最后一层实测仍为 `[B,512,16,14,14]`，可以把空间、时间两次聚合拆开验证。这里没有预设它是六个模型中的最终优胜者。

## 基线与动机

以下为 [backbone_v1](BACKBONE_EXPERIMENTS.md) 官方验证集的 seed 42 结果。所有指标取同一验证 AUC 最佳轮，阈值固定为 0.5。

| 验证集 | 最佳轮 | AUC | 准确率 | Macro-F1 | 敏感度 | 特异度 | 良性误报 | 恶性漏报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WHBUS | 12 | 89.12% | 67.57% | 65.53% | 100% | 40.00% | 12/20 | 0/17 |
| MICCAI-BUV | 5 | 78.85% | 67.57% | 52.16% | 95.83% | 15.38% | 11/13 | 1/24 |

两组都有较多良性误报。分数整体偏移、训练分布和校准都可能产生这种表现。仅凭混淆矩阵不能判定是背景或时间聚合导致了误报。

### 训练集上的补充观察

用已有 MC3 最佳权重关闭增强与 dropout，只前向各自的训练视频。每段取中点，先对每个时间位置做空间均值。每个视频分别求时间距离为 1、距离至少为 8 的位置对的平均余弦相似度，表中报告这些视频均值的中位数。最后一列统计把原线性头分别作用到 16 个位置后，恶性与良性 logit 之差在同一视频中既有正值又有负值的视频数。

| 训练集 | 抽到重复帧索引的视频 | 相邻相似度 | 远处相似度 | 相邻均值更高 | 两种符号都出现 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WHBUS | 0/147 | 0.9100 | 0.8755 | 147/147 | 88/147 |
| MICCAI-BUV | 0/148 | 0.9243 | 0.8926 | 148/148 | 61/148 |

相似性可能同时反映真实切面相似和卷积感受野重叠。不同索引不保证像素内容不同。位置分数来自视频级分类头的分解，不能视作逐帧诊断。以上只描述已拟合模型的训练集表现，不能用来推断泛化提升。

MICCAI-BUV 勘误后的训练集中，147 个视频有宽高为正的框，共 21,251 个框。先求每个视频标注框面积占原图面积比例的中位数，再跨视频求四分位数，得到 **7.29%、10.97%、17.17%**。框内会包含周围组织，框占比也不等于深层特征的有效感受野。此统计仅用来提出假设，WHBUS 没有套用这一比例。训练和推理都不读框坐标。

可用 [probe_mc3_training.py](probe_mc3_training.py) 在已有基线结果的环境里复核这些数字。两个新增模块的代码在 [evidence_pooling.py](evidence_pooling.py)。

## 模块 A · 横向参照池化

**痛点**　原池化给每个空间位置同样的系数。局部征象占画面较小时，单纯平均可能稀释其贡献。直接突出响应最强的位置，也可能偏向整行都很亮的组织界面。希望让模型看到局部相对左右邻域的有符号差异，并保留绝对语义。

**依据**　[CCL，CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Ding_Context_Contrasted_Feature_CVPR_2018_paper.pdf) 使用局部和上下文对照。[Strip Pooling，CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hou_Strip_Pooling_Rethinking_Spatial_Pooling_for_Scene_Parsing_CVPR_2020_paper.pdf) 研究方向性长条池化。[LIP，ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Gao_LIP_Local_Importance-Based_Pooling_ICCV_2019_paper.pdf) 学习位置重要性用于下采样。[一项乳腺定量超声研究的方法部分](https://pmc.ncbi.nlm.nih.gov/articles/PMC7230148/) 提到在相同深度比较肿块与周围组织的回声，提供了尝试横向参照的动机。

**改造**　保留预训练主干的全部层。在最后一个特征图上，用无偏置的 1×1×1 投影得到两组各 16 通道的特征 U 和 V。第一组提供内容，第二组计算相对同一行左右各第 2、3、4 格的差异。跳过紧邻格以降低中心和参照高度重叠的影响。边缘仅统计有效邻居。若没有邻居则差异为零。

```text
ΔV(t,y,x) = V(t,y,x) − mean_valid V(t,y,x ± {2,3,4})
s(t,y,x) = wᵀ tanh([U(t,y,x), ΔV(t,y,x)])
a(t) = 0.5 / (H·W) + 0.5 · softmax_xy(s(t))
z(t) = Σ_xy a(t,y,x) · F(t,y,x)
```

差异只参与打分，加权对象仍为原 512 通道特征。评分层零初始化，起点为均匀空间平均。这个投影增加 16,416 个参数。横向参照仅近似同深度，扇扫、旋转增强和大病灶均可能让参照失效。权重图不能当作病灶定位标注。

## 模块 B · 邻帧支持与相似度校正的时间池化

**痛点**　扫查在一个切面上停留更久，该类信息就可能被等权平均重复计入。相反，只强调与众不同的帧，又容易突出孤立异常。这里尝试同时考虑学习到的重要性、邻帧支持、整段内的相似程度。

**依据**　[门控多实例学习，ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html) 从一组实例预测整体标签。[VLAD-BuFF，ECCV 2024，第 3.1 节](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06086.pdf) 在地点识别中用相似描述子的软计数削弱重复结构的影响。乳腺超声分类已有 [SAG-Net 的片段注意力](https://github.com/imzhangyd/SAG-Net) 和 [CKC-Framework，Medical Image Analysis 2026](https://www.sciencedirect.com/science/article/abs/pii/S1361841526001982) 的检测器选帧与关键帧先验。一般的时间加权已有先例。

**改造**　将软计数从图像局部描述子移到一段视频的 16 个时间位置。仅在特征序列内计算邻接支持和全局计数，无需检测器、指定关键帧或删帧。A 关闭时，z(t) 由普通空间均值得到。门控打分采用归一化后两条 16 维投影，评分层零初始化。相似度分支用 FP32 且停止梯度，以免特征直接沿校正项优化。

```text
s(t) = wᵀ [tanh(P·LN(z(t)) + b) ⊙ sigmoid(Q·LN(z(t)) + c)]
K(t,j) = exp((cos(z(t),z(j)) − 1) / 0.1)      K(t,t) = 1
g(t) = 0.25 + 0.75 · max_valid{ K(t,t−1), K(t,t+1) }
d(t) = Σ_j K(t,j)
p = softmax_t(s + log(g) − 0.5 · log(d))
v = Σ_t (0.5 / T + 0.5 · p(t)) · z(t)
```

假设一组 m 个位置互相完全相似，与其他组相似度近零，各组打分及局部支持相同。此时注意力分支给该组的未归一化总权重从正比于 m 变为正比于 √m。保留的均匀分支仍按帧数计权。B 的初始门控分数相等，固定校正从第一步起生效。新增 16,432 个参数。可能的反例是操作者恰好在最有价值的切面停留，或有用征象确实仅出现一次。相似度不能直接判定信息是否无用。

## 检验标准

使用 [官方划分](EXPERIMENT_PROTOCOL.md) 和 [backbone_v1 训练配置](BACKBONE_EXPERIMENTS.md)。各组从同一个 Kinetics-400 权重独立微调，均为 seed 42、16 帧、224×224、batch 4。复用原基线指标，新增训练不会接着已选好的基线权重微调。新参数使用分类头学习率，原 dropout 和二分类头保留。A、B 的参数各自独立初始化，使单模块和联合组可比。两者合计增加 32,848 个参数，相对基线 11,491,266 个参数约为 0.29%。

| 组别 | 空间聚合 | 时间聚合 | 两库新增训练数 |
| --- | --- | --- | ---: |
| `mean` | 均值 | 均值 | 0，复用原始 MC3 |
| `lateral` | A | 均值 | 2 |
| `support` | 均值 | B | 2 |
| `both` | A | B | 2 |

各库分别比较 A、B、A+B 对基线的 AUC 百分点变化，并看联合组能否超过两个单模块。同步检查固定阈值下的敏感度、特异度、Macro-F1、误报与漏报。两个验证集各 37 个视频，单个样本就会让准确率变化约 2.70 个百分点。验证集参与选模，且 MICCAI-BUV 存在已知同患者跨划分情况，不能据此声称患者独立测试或跨随机种子稳定改善。

首轮 6 项可以验证整体模块的贡献。若有收益，另备等参数对照 `spatial_control`（两组都用原始投影）与 `temporal_control`（只有门控，无邻接和密度校正），用于区分普通注意力和特定改造的贡献。它们不进入首轮队列。以上均为待实验验证的设计，未主张文献首创。

## 运行与恢复

从项目根目录运行。单卡模式共用原主干队列的训练锁。指定 `--after-backbones` 会等待主干队列完成全部 12 项。服务器使用已提交代码的快照，恢复时沿用对应 `launcher.json` 的命令。

```bash
python breast-ultrasound/probe_mc3_training.py --device cuda:0
python breast-ultrasound/run_pooling_ablation.py --plan-only
python -u breast-ultrasound/run_pooling_ablation.py --after-backbones --device cuda:0 --code-commit "$(git rev-parse HEAD)"
```

Linux 服务器有两张可用卡时，按 WHBUS、MICCAI-BUV 的顺序指定 GPU。两库并行，同库的三个消融逐项运行。GPU 0 等待原主干锁释放，其他卡使用各自的锁。启动前确认所选卡没有其他项目占用。

```bash
python -u breast-ultrasound/run_pooling_ablation.py --devices cuda:0 cuda:1 --code-commit "$(git rev-parse HEAD)"
```

每个新 run 输出到 `breast-ultrasound/runs/<dataset>/pooling_v1/mc3_18_<pooling>_seed42/`。单卡控制器目录为 `breast-ultrasound/artifacts/pooling_v1_seed42_queue/`，双卡控制器目录为 `breast-ultrasound/artifacts/pooling_v1_parallel/`。其中 `status.json` 记录队列状态，`comparison.csv` 与 `comparison.json` 每项完成后从逐视频预测复算，包含相对基线的百分点变化与新增、纠正的误报和漏报。相同计划重启时会跳过已核验结果，未完成任务从 `last.pt` 续训。
