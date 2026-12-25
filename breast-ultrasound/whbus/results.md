# WHBUS R3D-18 基线结果

本文记录旧的 16 帧、seed 42 基线；新协议的三个 seed 结果见 [whbus_v1 评估](results_whbus_v1.md)。

2026-12-25 核查服务器记录：训练于 **2026-12-24 23:45（UTC+8）**完成全部 50 轮，按照验证 AUC 选中的最佳模型为 **第 7 轮**。这是普通 R3D-18 基线，尚未加入创新模块。

训练使用官方 `tsm_train.txt`、`tsm_val.txt`：147 个训练视频（良性 81、恶性 66），37 个验证视频（良性 20、恶性 17）。训练前已检查 27,184 个帧文件，并为全部 184 个视频完成采样解码检查。

模型为 torchvision R3D-18，使用 Kinetics-400 预训练权重；每个视频采样 16 帧，RGB 输入，尺寸 112×112。训练参数为 seed 42、batch size 4、AdamW、学习率 `1e-4`、权重衰减 `1e-4`、余弦学习率衰减，共 50 轮。训练启用 AMP，验证使用 FP32。

**最佳模型的验证结果**

| 指标 | 结果 |
| --- | ---: |
| AUC | **85.59%** |
| Accuracy | **81.08%（30/37）** |
| Macro-F1 | 81.03% |
| 恶性类别 F1 | 80.00% |
| Balanced Accuracy | 81.18% |
| Sensitivity（恶性召回） | 82.35%（14/17） |
| Specificity（良性识别） | 80.00%（16/20） |
| 验证交叉熵损失 | 0.560918 |

混淆矩阵的行是真实类别，列是预测类别，恶性为阳性。

| 真实类别 | 预测良性 | 预测恶性 |
| --- | ---: | ---: |
| 良性 | 16 | 4 |
| 恶性 | 3 | 14 |

7 个错误中，4 个良性视频被判为恶性，3 个恶性视频被判为良性。已从服务器保存的 37 条逐视频预测独立复算 AUC、Accuracy、Macro-F1、Balanced Accuracy、Sensitivity、Specificity 和混淆矩阵，全部与 `summary.json` 一致；50 轮历史中的 AUC 最佳轮次也与摘要一致。

**训练过程的含义**

第 7 轮之后没有获得更高的验证 AUC。第 50 轮训练准确率已达 98.64%，但验证 AUC 为 77.35%、准确率为 72.97%，训练损失为 0.0374、验证损失为 1.0637，呈现明显过拟合。因此后续分析应使用保存的 `best.pt`。

单轮最高验证准确率是第 24 轮的 83.78%（31/37），该轮 AUC 为 81.76%。本实验按 AUC 选模，不能把第 7 轮的 AUC 和第 24 轮的准确率合并成同一个模型的结果。

![WHBUS 训练与验证曲线](results/r3d18_seed42/training_curves.png)

**公开论文中的 WHBUS 结果**

下表文献行来自 [E-ViM³ 论文 arXiv:2503.20258 v4，表 3（PDF 第 7 页）](https://arxiv.org/pdf/2503.20258#page=7)，核查版本更新于 2026-12-14。其中 SAG-Net 等既有模型的数字由该论文汇总；本项目尚未复现这些模型。各列均为百分比。

| 方法 | AUC | Accuracy | 恶性 F1 | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本次 R3D-18 | 85.59 | 81.08 | 80.00 | 82.35 | 80.00 |
| SlowFast | 85.00 | 83.78 | 82.35 | 82.35 | 85.00 |
| TSM | 84.41 | 81.08 | 81.08 | 88.24 | 75.00 |
| TimeSformer | 88.53 | 83.78 | 84.21 | 94.12 | 75.00 |
| SAG-Net | 89.71 | 91.89 | 91.43 | 94.12 | 90.00 |
| E-ViM³-p16 | 93.82 | 89.19 | 87.50 | 82.35 | 95.00 |

SAG-Net 是 WHBUS 发布论文的方法，原论文为 [Using Segment-Level Attention to Guide Breast Ultrasound Video Classification，ISBI 2024](https://ieeexplore.ieee.org/document/10635722)，数据与运行说明见 [作者仓库](https://github.com/imzhangyd/SAG-Net)。

与论文表格中的 SAG-Net 相比，本次 AUC 低约 **4.12 个百分点**，准确率低约 **10.81 个百分点**；与 E-ViM³-p16 相比，AUC 低约 **8.23 个百分点**。E-ViM³-p16 的 AUC 更高，但该表中 SAG-Net 的准确率更高，两项指标反映的侧重点不同。

这些数字可用于定位基线水平，严格比较还需统一训练和评估设置。论文使用 WHBUS 的 8:2 训练/验证划分；本次沿用发布清单，但尚未逐项核对论文代码中的视频清单与本次是否完全一致。本次为单 seed、16 帧输入；[SAG-Net 作者示例](https://github.com/imzhangyd/SAG-Net)使用 8 段、每段 7 帧。E-ViM³ 的附录表 9、10 使用 64 帧输入、自监督预训练，并在微调中使用 EMA；其预训练数据和增强设置也与本次不同。[E-ViM³ 方法与附录](https://arxiv.org/pdf/2503.20258)

验证集同时用于选模和报告指标，结果应称为**验证集成绩**。37 个视频的验证集里，一个视频就影响约 2.70 个百分点的准确率；当前单次实验不能说明多个百分点的差距具有统计显著性。现有数据检查也不等于已经证明患者层面独立。

**结果保存位置**

- [最佳结果与完整配置](results/r3d18_seed42/summary.json)、[50 轮训练历史](results/r3d18_seed42/history.csv)、[训练曲线](results/r3d18_seed42/training_curves.png)已保存到本目录下。
- 本地原始快照、验证预测、复算记录和来源校验记录位于 `../artifacts/whbus_results/r3d18_seed42/`（相对于本 WHBUS 目录）。
- 服务器输出目录：`/mnt/nas/yizheng/ljj/EI/breast-ultrasound/runs/whbus/r3d18_seed42/`，其中 `best.pt` 为第 7 轮最佳模型，`last.pt` 为完成第 50 轮的续训检查点。
- 数据清单指纹：`ddb54013b786468a983f885db77dc402981e808f90403e6e0b084ba528885c62`。
