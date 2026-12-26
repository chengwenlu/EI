# 两个数据集的 backbone 串行比较

本组实验采用 [官方划分协议](EXPERIMENT_PROTOCOL.md)，分别在 WHBUS 和 MICCAI-BUV 上比较六种视频 backbone。按用户要求，本轮先固定 **seed 42** 初筛，共 **12 个 run**。所有 run 逐个执行，不同时启动两个训练进程。此前已完成的六个 seed 42 run 继续保留，输入、优化和选模条件不变，未执行的 seed 43、44 不再排入本轮队列。

官方划分只固定样本归属，seed 还影响二分类头初始化、训练打乱、分段随机抽帧、数据增强、dropout 和 stochastic depth。验证采样保持确定性。单 seed 是本轮计算预算下的初筛安排，并非假定随机性没有影响；结果接近的候选需要后续重复，才能判断差异是否稳定。

## 模型范围

| CLI 名称 | 模型 | 比较价值 | 初始化 |
| --- | --- | --- | --- |
| `r3d18` | R3D-18 | 标准 3D 卷积参照 | torchvision Kinetics-400 V1 |
| `r2plus1d18` | R(2+1)D-18 | 分解空间、时间卷积 | torchvision Kinetics-400 V1 |
| `mc3_18` | MC3-18 | 混合 2D/3D 卷积 | torchvision Kinetics-400 V1 |
| `tsm_resnet50` | TSM-ResNet50 | 2D 主干与低参数时间建模 | 作者 Kinetics-400 RGB、uniform16、shift8/blockres 检查点 |
| `swin3d_t` | Video Swin-T | 局部窗口视频 Transformer | torchvision Kinetics-400 V1 |
| `mvit_v2_s` | MViTv2-S | 多尺度视频 Transformer | torchvision Kinetics-400 V1 |

模型入口为 [models.py](models.py)，权重 URL、身份和归一化参数集中在 [backbone_specs.py](backbone_specs.py)。TSM 按作者的 blockres 放置时间移位，不做 temporal pooling；逐帧分类后平均 logits，训练时更新全部 BatchNorm。加载 TSM 时严格核对所有主干参数，仅替换原 400 类分类头。[TSM 官方模型](https://github.com/mit-han-lab/temporal-shift-module#pretrained-models)、[第三方声明](THIRD_PARTY_NOTICES.md)

这里比较的是使用各自公开 Kinetics-400 检查点的模型。发布方的上游初始化和预训练配方不同，不能声称已经完全控制预训练过程，也不能把本组结果当作各架构分别调优后的性能上限。

## 本组共同训练条件：backbone_v1

设置文件为 [configs/backbone_v1.json](configs/backbone_v1.json)。这是新的实验组，历史 `legacy`、`whbus_v1` 的输入和结果仍独立保留；R3D-18 也在本组重新训练，才能与其他 backbone 比较。

| 项目 | 本组设置 |
| --- | --- |
| 官方划分 | WHBUS 147/37；MICCAI-BUV 勘误后 148/37；每次训练核对完整数据指纹 |
| 输入 | RGB、16 帧、224×224，物理 batch size 4，无梯度累积 |
| 时间采样 | 训练分段随机；验证分段中点；每视频单 clip |
| 空间处理 | 各模型共同使用现有缩放和 clip 一致增强；验证直接缩放到 224×224 |
| 归一化 | 三个 3D CNN 使用其 K400 均值/标准差；TSM、Swin 使用 ImageNet 参数；MViT 使用 0.45/0.225 |
| 初始化 | 各自官方 Kinetics-400 检查点，每个 run 独立初始化二分类头 |
| 优化器 | AdamW；主干 LR 1e-5、分类头 LR 1e-4；weight decay 0.01，norm/bias 不衰减 |
| 调度 | 5 轮预热，从峰值 10% 起；之后余弦衰减至峰值 1% |
| 正则化 | 头部 dropout 0.3、label smoothing 0.05、梯度裁剪 1.0；两个 Transformer 的 stochastic depth 最大值均为 0.1 |
| 增强 | 同 clip 一致：水平翻转 0.5、亮度/对比度 ±15%、旋转 ±10°、裁剪保留 90%～100% 面积 |
| 预算 | 最多 60 轮；第 20 轮起允许早停，patience 12、AUC min delta 0.001 |
| 选模 | 验证 AUC 最大；同分比较 Macro-F1、较低验证损失 |
| 精度与决策 | CUDA 训练 AMP；验证 FP32；两类 argmax，固定阈值 0.5 |
| 汇报 | 每数据集、每模型的 seed 42 单次结果，逐视频预测独立复算指标；不提供跨 seed 标准差 |

16 帧、224×224 满足 torchvision MViTv2-S 的固定输入要求；Swin 使用同样的 16 帧进行本组比较，而非直接复刻其原始 32 帧评估配方。[MViTv2-S 输入说明](https://docs.pytorch.org/vision/0.19/models/generated/torchvision.models.video.mvit_v2_s.html)、[Swin-T 权重说明](https://docs.pytorch.org/vision/0.19/models/generated/torchvision.models.video.swin3d_t.html)

官方划分只固定样本归属，不能保证与论文其他训练、采样、预训练和评估细节完全一致。验证集同时参与选模，不能称为独立测试集；MICCAI-BUV 已知同患者跨划分的限制仍适用。

## 运行

从项目根目录执行。先缓存官方权重；`--proxy` 仅用于直连失败时的可选回退。

```bash
python breast-ultrasound/prepare_backbones.py
python -u breast-ultrasound/run_backbone_queue.py --device cuda:0 --code-commit "$(git rev-parse HEAD)"
```

检查很短，在每个 backbone 首次进入队列时执行：只跑一个 batch 的 WHBUS 训练和一个 batch 的 MICCAI-BUV 验证，检查完整输入尺寸、权重加载、梯度、显存及分类头保存读取。通过后立即开始该模型的正式训练。公共训练入口另以小型模型验证中断恢复，不做额外的调参训练。

单 batch 没有用于校准 AMP 缩放值的前置训练批次，短检查使用保守的初始 scale 1024，以免将默认 scale 65536 的首次溢出误判为模型失败。正式训练仍使用原来的自适应 GradScaler，训练参数和已完成结果不变。

权重也可以后台分批准备，使用 `--weights-manifest` 指定包含全部官方 URL、最终路径和已校验 SHA-256 的 `staging` 清单。队列在首次使用某个模型前等待其文件就绪，严格核对摘要，再做上述短检查；不会替换预训练来源。这样已就绪的模型可先训练，其他权重传输继续进行。某个权重等待超过两小时会暂停并报告错误。

队列按 backbone → 数据集排序：先在两个数据集完成 R3D-18 seed 42，再依次完成其余模型 seed 42。各任务显式传递数据路径、backbone、协议和 seed。

单独训练也可使用同一入口：

```bash
python breast-ultrasound/train.py --dataset whbus --backbone mvit_v2_s --protocol backbone_v1 --seed 42 --device cuda:0
```

## 输出、监控与恢复

每个 run 的输出为 `breast-ultrasound/runs/<dataset>/backbone_v1/<backbone>_seed<seed>/`。除已有训练输出外，`model.json` 记录权重来源/摘要、归一化、参数量和输入形状。

单 seed 控制器运行目录为 `breast-ultrasound/artifacts/backbone_v1_seed42_queue/`；此前三 seed 计划的运行目录 `breast-ultrasound/artifacts/backbone_v1_queue/` 保留为历史记录，旧控制器已因权重等待超时退出。权重仍共用 `artifacts/torch/hub/checkpoints/`。以下命令使用 `--runtime` 指定单 seed 目录；服务器实际命令与快照见该目录的 `launcher.json`。

| 文件 | 内容 |
| --- | --- |
| `weights.json` | 官方权重路径、URL、SHA-256 与准备状态 |
| `preflight.json`、`preflights/` | 逐模型的单 batch 检查、两套数据指纹和显存占用；全部检查结束前标记 partial |
| `launcher.json` | 服务器启动命令、PID、代码提交与快照路径 |
| `plan.json` | 全部任务、代码摘要、权重摘要及不可变计划身份 |
| `plan_history/` | 兼容控制器或短检查更新前的完整计划记录 |
| `status.json` | 当前任务/PID、完成数、各任务状态；失败时暂停队列 |
| `logs/<dataset>__<backbone>__seed<seed>.log` | 每个任务的独立训练日志 |
| `results.json`、`results.csv`、`runs.csv` | 每个 run 完成后自动更新的汇总及逐视频复算后的指标 |

服务器启动使用已提交代码的独立快照；后续更新项目工作树不会改变队列运行的代码。控制器和训练子进程在 Linux 共享队列锁，防止控制器意外退出后重复启动并行任务。

恢复时使用 `launcher.json` 中记录的快照和命令。队列跳过已完成且核验通过的 run，为未完成且存在 `last.pt` 的 run 自动添加 `--resume`，其余任务独立初始化。改变训练代码、训练配置、任务计划或权重会拒绝续接；仅控制器或短检查逻辑的兼容修复可归档旧计划后继续，并保留原检查的来源记录。失败不会自动降低某一个模型的 batch size 或更换预训练来源。

仅重新汇总已完成结果：

```bash
python breast-ultrasound/run_backbone_queue.py --aggregate-only
```

本轮每组只计划一个 seed，完成后该组 `complete=true`，跨 seed 标准差字段为 `null`。这不代表已经检验重复稳定性。历史 run 的 `comparison_seeds` 可能仍记录旧三 seed 计划；实际比较范围以新队列的 `plan.json` 和每个 run 的 `seed` 为准，不改写已有配置记录。
