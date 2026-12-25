# WHBUS 固定训练协议：whbus_v1

本协议仅用于 **WHBUS** 的后续 R3D-18 基线和模块比较。参数文件为 [configs/whbus_v1.json](../configs/whbus_v1.json)，训练入口会自动读取它。MICCAI-BUV 继续使用原有设置。

数据归属统一遵循 [官方划分与实验比较规则](../EXPERIMENT_PROTOCOL.md)：直接读取作者的 `tsm_train.txt`、`tsm_val.txt`，固定 147/37；三个 seed 不重新划分。2026-12-25 已核对原配置与 `whbus_v1` 各三个 run，全部与发布清单逐项一致，后续 backbone 和模块比较继续使用同一划分。

制定依据是[第一版基线](results.md)：训练集只有 147 个视频，第 7 轮达到最佳验证 AUC，而第 50 轮训练准确率达到 98.64%、验证准确率降为 72.97%。新协议着重减缓预训练主干的更新、加强适度正则化，并明确停止与汇报规则。三 seed 实验现已完成，观察到 AUC 提高、准确率和特异度下降；完整结果与比较限制见 [whbus_v1 评估](results_whbus_v1.md)。

| 项目 | 固定设置 |
| --- | --- |
| 划分与标签 | 官方 147/37 训练/验证清单；良性 0、恶性 1 |
| 输入 | 每视频 32 帧、RGB、112×112；Kinetics-400 均值与标准差 |
| 时间采样 | 训练分段随机采样；验证每段取中间帧，单视频单 clip |
| 初始化 | R3D-18 的官方 Kinetics-400 权重；全模型微调 |
| 物理 batch size | 8，不使用梯度累积 |
| 优化器 | AdamW，默认 β=(0.9, 0.999)、ε=1e-8 |
| 峰值学习率 | 主干 `1e-5`；分类头 `1e-4` |
| 学习率调度 | 前 5 轮线性预热：峰值的 10% → 100%；之后余弦下降，最终为峰值的 1% |
| 权重衰减 | `0.01`；归一化参数与 bias 不衰减 |
| Dropout | 池化后、分类头前，概率 0.3 |
| 损失 | 训练交叉熵，label smoothing=0.05；验证使用无平滑交叉熵 |
| 梯度裁剪 | 总 L2 范数上限 1.0，AMP 反缩放后裁剪 |
| 训练预算 | 最多 60 轮；第 20 轮起允许早停 |
| 早停 | 主指标连续 12 轮未超过历史值至少 0.001（AUC 0.1 个百分点）时停止 |
| 最佳模型 | 最大验证 AUC；同分时依次比较 Macro-F1、较低验证损失 |
| 精度 | CUDA 训练使用 FP16 AMP；验证使用 FP32 |
| 分类决策 | 两类概率 argmax，相当于恶性概率 0.5 阈值；不在验证集另调阈值 |
| 正式重复 | seeds **42、43、44**；报告三次结果的均值及样本标准差 |

32 帧提高整段视频的时间采样密度，并不增加主干参数量；短于 32 帧的视频仍通过既有采样器重复取帧。batch size 从 4 增至 8，主干学习率从 `1e-4` 降为 `1e-5`，是针对小训练集的保守微调选择。具体数值是本项目的起始设置，并非论文已证实的 WHBUS 最优超参数。

训练增强对**同一个 clip 的全部帧使用同一组参数**：水平翻转概率 0.5、旋转范围 ±10°、裁剪后保留 90%～100% 的图像面积、亮度和对比度系数均在 0.85～1.15 之间。验证没有随机空间增强。训练和验证的损失定义不同，分析过拟合时应同时检查验证 AUC 与其他指标。

预热、label smoothing、归一化参数不做衰减及重复实验的原则参考 [PyTorch 官方训练方法说明](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/)。该资料研究的是 ImageNet，不能作为本协议在 WHBUS 上有效的实验依据。

**后续比较规则**

先按本协议重新训练普通 R3D-18，再比较新模块。基础模型和加模块模型使用相同清单、输入、预训练来源、优化器、训练预算、早停和三个 seeds，每个 seed 均从同一预训练来源独立开始。每次只汇报所选轮次的整组指标，不拼接各轮最高值，也不挑最高的 seed 报告。旧的 16 帧基线保留为历史记录。

验证集兼用于选模，不能称为独立测试集。37 个验证视频中，改变一个视频的预测就影响约 2.70 个百分点的准确率；三次重复能反映随机训练波动，不能替代独立测试或患者层面的验证。主实验固定使用官方清单以便与文献对照。

**运行与保存**

从项目根目录执行，先查看完整生效配置，再检查数据或训练单个 seed：

```bash
python breast-ultrasound/train.py --dataset whbus --print-config
python breast-ultrasound/train.py --dataset whbus --check-data
python breast-ultrasound/train.py --dataset whbus --device cuda:0 --seed 42
```

正式比较依次执行三个 seeds，例如服务器上：

```bash
for seed in 42 43 44; do
  /mnt/nas/yizheng/ljj/env/mvi/bin/python -u breast-ultrasound/train.py \
    --dataset whbus --device cuda:0 --seed "$seed" || break
done
```

新输出目录为 `breast-ultrasound/runs/whbus/whbus_v1/r3d18_seed<seed>/`。每次记录完整配置、协议名、相对固定协议的覆盖项、数据指纹、主干与分类头学习率、逐轮指标、最佳预测与检查点。`summary.json` 明确记录计划轮数、实际轮数及是否早停。

断点续训从该输出目录读取原配置，不能在同一 run 中改变正则化、学习率、输入、早停或增强参数：

```bash
python breast-ultrasound/train.py --dataset whbus --device cuda:0 --seed 42 --resume
```

旧基线可通过 `--protocol legacy` 选择，或对旧输出目录直接使用 `--output ... --resume`。更改固定配置后必须给协议使用新版本名；CLI 临时覆盖仅供明确记录的独立试验，正式 `whbus_v1` 比较应保持 `protocol_overrides` 为空。

**2026-12-25 01:53（UTC+8）服务器启动记录**

已启动 GPU 0 上的正式三 seed 串行实验，顺序为 `42 → 43 → 44`。三次使用提交 `007bb8677d68888cbe86a53d1fc53772b92053a8` 的同一份代码快照，均从官方 Kinetics-400 权重独立初始化。启动时 seed 42 的 `protocol_overrides` 为空，实际输入为 32 帧、112×112、batch size 8。

服务器控制器 PID 为 `2277288`，首个训练 PID 为 `2277289`。运行目录相对于服务器项目根目录为 `breast-ultrasound/artifacts/whbus_v1_experiments/`：`launcher.json` 保存启动命令和代码来源，`status.json` 保存三个 seed 的运行状态，`seed42.log`、`seed43.log`、`seed44.log` 保存各自日志。代码快照位于该目录的 `code_20261224_175305/`。后台控制器与 SSH 会话分离；检查或恢复任务前，先核查状态、实际 PID 和输出目录的 `.run.lock`，避免重复开训。

训练输出仍位于上文的 `runs/whbus/whbus_v1/r3d18_seed<seed>/`。三个 seed 已于 2026-12-25 04:13（UTC+8）全部正常早停完成；控制器已在 `runs/whbus/whbus_v1/` 写入 `comparison_summary.json` 和 `comparison_metrics.csv`，保存逐 seed 的最佳验证结果、三次均值及样本标准差（ddof=1）。

**2026-12-25 12:48（UTC+8）补跑旧配置，建立三对三对照**

按用户确认，保留旧配置已完成的 seed 42，串行补跑 seed 43、44。超参数复用原始基线：16 帧、112×112、batch size 4、50 轮、AdamW、学习率和权重衰减均为 `1e-4`、原有余弦衰减和增强、Kinetics-400 初始化、验证 AUC 选模。补跑使用原始实现 `4d087fc55218941b7a2f1c65f7ae7779b27dcd47` 的固定代码快照；仓库主分支则通过 GitHub push/pull 保持最新，用途分别是复现实验与同步项目记录。

控制器 PID 为 `3241929`，seed 43 启动 PID 为 `3241931`，设备为 GPU 0。运行记录位于服务器 `breast-ultrasound/artifacts/whbus_legacy_comparison/`：`launcher.json` 保存来源与参数，`status.json` 保存进度，`seed43.log`、`seed44.log` 保存日志，`code_20261225_044842/` 为原始实现快照。新输出为 `breast-ultrasound/runs/whbus/r3d18_seed43/` 和 `r3d18_seed44/`。

全部完成后，控制器会在服务器 `breast-ultrasound/runs/whbus/` 写入 `legacy_comparison_summary.json`，以及 `protocol_comparison_legacy_vs_whbus_v1.json`、同名 CSV。汇总使用两套配置各自的 42、43、44 三个 seed，报告均值、样本标准差（ddof=1）和同 seed 的新减旧差值；仍按相同官方验证清单、固定决策规则和各自选中的最佳轮次比较。
