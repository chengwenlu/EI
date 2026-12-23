# 分类一致性引导的冗余校正注意力

代码中的聚合模式为 `redundancy_attention`，配置位于 `configs/redundancy_attention.yaml`。

## 研究依据与拟研究贡献

AGDR-MIL（2026）通过注意力分级、余弦引导和局部/全局分支处理病理图像的实例冗余。本模块借鉴其中联合考虑注意力与特征关系的思路，将帧间分类预测的一致性用于调制重复度估计。[AGDR-MIL 原文](https://www.sciencedirect.com/science/article/abs/pii/S1746809426001801)

DG-MFM 于 2026 年 11 月在线发表，采用差异引导的关键帧选择、多帧建模与注意力融合进行超声视频分类。这项工作提供了超声多帧去冗余的近期研究背景。[DG-MFM 文献记录与摘要](https://pubmed.ncbi.nlm.nih.gov/43013927/)

本实现针对 AHU 的多帧样本分类，沿用现有 ResNet-18、注意力评分网络和 13 类分类头，增加由分类一致性调制的重复度估计及可学习的对数校正。当前实现属于候选研究方法，其贡献范围和分类收益需结合完整相关工作比较及实验结果确定。

## 计算过程

有效帧特征为 $h_i$，原始注意力分数为 $s_i$。将共享分类头应用到每一帧，得到 $q_i=\operatorname{softmax}(Wh_i+b)$。

视觉相似度经阈值映射得到 $v_{ij}$，分类一致性为 $c_{ij}$。

$$
v_{ij}=\operatorname{clip}\left(1-\frac{1-\cos(h_i,h_j)}{1-\tau},0,1\right),\qquad
c_{ij}=\operatorname{clip}(\cos(q_i,q_j),0,1).
$$

对于不同有效帧，重复度亲和力为 $r_{ij}=v_{ij}c_{ij}$。每帧的重复度包含值为 1 的自身贡献。

$$
d_i=1+\sum_{j\ne i}r_{ij},\qquad
w_i=\operatorname{softmax}_i(s_i-\lambda\log d_i),\qquad
z=\sum_i w_i h_i.
$$

聚合特征 $z$ 输入同一分类头完成样本级预测。所有填充帧由现有掩码排除，单帧样本的权重为 1。两个零特征之间的相似度约定为 1，零特征与非零特征之间约定为 0。

默认 $\tau=0.9$，这是特征余弦相似度的初始超参数。$\lambda=\operatorname{sigmoid}(\rho)$，初始值为 0.5，新增可学习参数共 1 个。首版对相似度分支输入停止梯度，编码器、分类头、注意力评分网络及 $\rho$ 通过样本级交叉熵训练。帧级概率属于样本标签监督下的弱估计。

相似度、概率、重复度和注意力归一化采用 float32 计算，兼容现有 AMP 路径。默认 8 帧对应一个 8×8 的亲和力矩阵。

## 性质与消融

固定 $\lambda=1$ 且不同帧组之间的亲和力为 0 时，组内完全相同帧的重复次数可在权重归一化中抵消。可学习的中间强度提供部分校正，实际近似重复帧的预测稳定性由扰动实验检验。

| 实验设置 | 配置项 |
|---|---|
| 完整模块 | 默认配置 |
| 仅视觉重复度 | `redundancy_semantic: false` |
| 固定全强度校正 | `redundancy_learnable: false`、`redundancy_strength: 1.0` |
| 零强度对照 | `redundancy_learnable: false`、`redundancy_strength: 0.0` |

可学习强度的初始值需在 `(0,1)`，固定强度允许 `[0,1]`。在同一评分网络权重下，零强度对照得到普通注意力结果。各消融配置可通过独立的 `--config` 和 `--output` 保存。

## 正式入口

以下训练命令在服务器上执行。

```bash
python -u train.py --config configs/redundancy_attention.yaml --device cuda:0
```

评估与重复帧实验使用现有入口。

```bash
python -u evaluate.py --checkpoint runs/redundancy_attention_seed42/best.pt \
  --device cuda:0 --output reports/redundancy_attention_validation

python -u analyze_redundancy.py predictions \
  --checkpoint runs/redundancy_attention_seed42/best.pt \
  --device cuda:0 --output reports/redundancy_attention_repetition
```

`FrameClassifier` 的新模式额外返回 `base_weights`、`redundancy_density`、`redundancy_affinity` 和 `correction_strength`，分别用于检查原始注意力、重复度、帧间亲和力与校正强度。现有评估入口导出分类指标与预测，重复帧入口记录帧组总权重和预测变化。

主比较采用平均池化、普通注意力与完整模块，消融比较分类一致性和可学习强度的作用。结合已有 SSIM 统计固定样本分组，分别观察不同冗余程度下的收益。已有跨划分精确重复记录需纳入评估局限，并据此安排分组划分复核。
