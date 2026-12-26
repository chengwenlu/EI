# 官方划分与实验比较规则

WHBUS 和 MICCAI-BUV 的主实验统一沿用数据作者发布的固定训练/验证划分。后续 backbone 比较和模块消融均使用这些清单；不重新随机划分，不将五折结果混入主实验表。42、43、44 是重复训练的随机种子，改变初始化、抽帧、增强和训练顺序，不改变视频的训练/验证归属。

历史 WHBUS `whbus_v1` 和 MICCAI-BUV `legacy` 保留各自设置。[六 backbone 比较](BACKBONE_EXPERIMENTS.md) 使用共同的 `backbone_v1` 设置。[WHBUS 输入配置实验](whbus/INPUT_STUDY.md) 在官方训练集内部划分三折，按折内 ACC 保存模型。

## 文献依据与核实范围

| 来源 | 可核实的内容 |
| --- | --- |
| [SAG-Net 官方仓库](https://github.com/imzhangyd/SAG-Net#test) | WHBUS 公开命令明确指定作者的 `tsm_train.txt`、`tsm_val.txt`。BUV 示例未列出完整标注路径，不能仅凭这个命令逐条认证其 BUV 视频归属。 |
| [CVA-Net 官方仓库](https://github.com/jhl-Det/CVA-Net#dataset-preparation) | MICCAI-BUV 发布训练、验证两份 JSON；README 示例名为 `train.json`、`val.json`。作者另在 [News](https://github.com/jhl-Det/CVA-Net#news) 公布重复视频和标签勘误。 |
| [E-ViM³ 论文附录 B](https://arxiv.org/pdf/2503.20258) | MICCAI-BUV 使用数据作者选出的 20% 验证样本；WHBUS 采用约 8:2 训练/验证划分。该处描述的是固定划分，并非五折交叉验证。 |

这些证据支持本项目沿用作者固定划分，以衔接上述代表方法。论文未公布逐视频清单及摘要时，不能把相同的 8:2 比例当作逐条视频归属完全相同的独立证明，也不能据此断言所有使用这两个数据集的论文都采用相同协议。

MICCAI-BUV 原始任务是病灶检测。本项目和 E-ViM³ 的乳腺视频分类实验按视频良恶性标签评价；检测的 mAP 与分类的 AUC、Accuracy 不属于同一指标。

## 实际文件与样本数

下列路径相对于服务器项目根目录 `/mnt/nas/yizheng/ljj/EI/`，一个视频为一个分类样本。

| 数据集 | split | 作者发布的文件 | 良性 | 恶性 | 合计 |
| --- | --- | --- | ---: | ---: | ---: |
| WHBUS | train | `dataset/WHBUS/tsm_train.txt` | 81 | 66 | 147 |
| WHBUS | val | `dataset/WHBUS/tsm_val.txt` | 20 | 17 | 37 |
| MICCAI-BUV | train | `dataset/MICCAI-BUV/extracted/imagenet_vid_train_15frames.json` | 58 | 90 | 148 |
| MICCAI-BUV | val | `dataset/MICCAI-BUV/extracted/imagenet_vid_val.json` | 13 | 24 | 37 |

MICCAI-BUV 数量已应用作者勘误：从训练清单排除 `benign/x66ef02e7f1b9a0ef` 这一重复视频，并将作者指出的四段同患者视频标签统一为恶性。其余视频保持原来的 train/val 归属。原始文件和 JSON 保留不变，修正在加载后的分类样本清单中生效。原始训练清单有 149 段，修正后为 148 段；总计使用 185 段视频。

加载器按完整标注对读取；支持作者 README 中的旧名称 `train.json`、`val.json`。正式结果使用上表核实的发布文件，不允许混合两套标注或仅按目录重新划分。文件名中的 `15frames` 也不是划分算法，当前视频分类从目录内完整序列采样。

## 后续比较与报告

1. 同一数据集的所有 backbone、基础模型和创新模块共享完全相同的视频归属与勘误后标签。WHBUS 和 MICCAI-BUV 分别训练、分别汇报。
2. 同一项 backbone/模块对比同时固定输入、采样、预训练条件、优化器、训练预算及选模规则。改变这些设置需要建立新的实验组并重跑该组基础模型；仅使用相同官方划分还不足以构成相同实验条件。
3. 实际训练次数以各实验组声明为准：历史 WHBUS `whbus_v1` 已完成 seeds 42、43、44，汇报均值和样本标准差；新的 `backbone_v1` 主干初筛按用户要求只用 seed 42，在两个数据集共跑 12 项，汇报单次结果。后续需要验证重复稳定性时再单独声明追加 seeds。重复次数不改变本文件规定的划分。
4. `backbone_v1` 用最大验证 AUC 选择 epoch，`whbus_input_v1` 用最大折内验证 ACC 选择 epoch。报告所选轮次的整组指标。分类采用两类 argmax，即恶性概率 0.5 阈值。
5. 验证集参与选模，结果称为官方划分下的验证集结果，不称为独立测试集结果。各 run 保存 `data.json`、数据指纹、配置及逐视频预测；续训仍校验原始指纹。
6. 保留 MICCAI-BUV 官方归属后，已知同患者的四段视频仍是两段在 train、两段在 val。因此不能宣称患者独立验证；未来若另做患者分组评估，须作为不同协议单独报告，其分数不直接替代文献固定划分分数。

## 2026-12-25 服务器核对结果

核查时间为 08:35 UTC（北京时间 16:35），服务器代码提交为 `5de5eccc371feb74d521bcb95378b0429da95885`。从发布文件独立重建视频 ID 和修正后的标签，逐项比对服务器保存的实验清单，而非只核对样本数量。

| 已核查对象 | 数量 | 视频归属和标签是否一致 |
| --- | ---: | --- |
| WHBUS 原配置，seeds 42、43、44 | 3 个 run | 全部一致 |
| WHBUS `whbus_v1`，seeds 42、43、44 | 3 个 run | 全部一致 |
| MICCAI-BUV，seed 42 | 1 个 run | 一致 |
| MICCAI-BUV 准备流程的 `data_audit.json` | 1 份 | 一致 |

这两套数据均无相同视频 ID 跨 train/val；这不等于患者独立。全部已核查 run 原本已使用作者划分，无须为本次协议确认重跑。

现有完整数据清单指纹：

| 数据集 | `data.json` 的 fingerprint |
| --- | --- |
| WHBUS | `ddb54013b786468a983f885db77dc402981e808f90403e6e0b084ba528885c62` |
| MICCAI-BUV | `3dffeebf9a6269cead7d319f45a2cd3ddc3ad59c9599b173eaf1d0376a6e5fdc` |

本次服务器上发布文件的 SHA-256 如下，用于追踪实际使用的文件版本；这些摘要是本项目计算的，并非作者另行公布的校验值。

| 文件 | SHA-256 |
| --- | --- |
| WHBUS `tsm_train.txt` | `4ab9dd7cdb39a5948566f48a941b6600b1cb708db1ea5111a38b9d923011a61f` |
| WHBUS `tsm_val.txt` | `42f9695400b97ff6f6cb565c3eb47b90f224b9ce496ced5abed9a4bd8fba30fc` |
| MICCAI-BUV `imagenet_vid_train_15frames.json` | `a0a8a0c3b48c670e796595fd57a5090b0508bd97886e3c85ccd12be034f9a74c` |
| MICCAI-BUV `imagenet_vid_val.json` | `ae9e76d96278b6954af17a033d50b04116095c12ae7a798fc70f0f8872d6f9f4` |

原始核查报告保存在本地忽略目录 `breast-ultrasound/artifacts/official_split_audit.json`。本次只读取服务器数据和实验记录，不操作数据下载或训练进程。
