# 乳腺超声视频研究

本研究使用 **MICCAI-BUV 和 WHBUS**。本地研究目录以 `F:/project/ei/` 为基准，原始数据目录以服务器项目根目录 `/mnt/nas/yizheng/ljj/EI/` 为基准。

| 数据集 | 本地研究相对路径 | 服务器数据相对路径 |
| --- | --- | --- |
| MICCAI-BUV | [breast-ultrasound/miccai-buv/](miccai-buv/README.md) | `dataset/MICCAI-BUV/` |
| WHBUS | [breast-ultrasound/whbus/](whbus/README.md) | `dataset/WHBUS/` |

下载脚本相对于本目录分别是 [../download_miccai_buv.py](../download_miccai_buv.py) 和 [../download_whbus.py](../download_whbus.py)。下载进度位于各自服务器数据目录的 `download_status.json`。

下载方式见 [下载与校验记录](downloads.md)，可复用代码见 [AHU 归档](../archive/ahu-2025/README.md#可复用代码)。

## 数据加载与模型

[MC3-18 模块消融](POOLING_ABLATION.md) 说明横向参照池化、邻帧支持与相似度校正的时间池化，列出两套训练集的观察、论文来源、消融与结果核验方式。

新的 [六 backbone 串行比较](BACKBONE_EXPERIMENTS.md) 使用 `backbone_v1`：R3D-18、R(2+1)D-18、MC3-18、TSM-ResNet50、Video Swin-T、MViTv2-S，在两个数据集上各固定 **seed 42** 初筛，共 **12 个 run**。输入统一为 16 帧、224×224、batch size 4，使用各自官方 Kinetics-400 检查点。该组单独保存，不与历史 112×112 的结果混排；单次结果不代表已经验证训练稳定性。

主实验统一遵循 [官方划分与实验比较规则](EXPERIMENT_PROTOCOL.md)：WHBUS 为 147/37，MICCAI-BUV 应用作者勘误后为 148/37。所有 backbone 和模块对比保留作者的视频归属，seed 仅用于重复训练。2026-12-25 已逐项核对服务器现有 7 个 run，均符合发布清单，无须因划分问题重跑。

[dataset.py](dataset.py) 按官方训练、验证清单，以一个视频为一个样本，标签固定为 `benign=0`、`malignant=1`。MICCAI-BUV 使用 COCO JSON 中的帧路径确定视频归属，从 `rawframes/` 读取完整视频。WHBUS 使用 `tsm_train.txt` 和 `tsm_val.txt`，将清单里的作者绝对路径映射到实际解压位置。

WHBUS 新实验使用 [whbus_v1 固定训练协议](whbus/TRAINING.md)，分段采样 32 帧；MICCAI-BUV 保持原来的 16 帧设置。训练时在每段内随机取帧，验证时取段中间帧，短视频通过重复采样组成固定长度输入。帧转为 RGB，模型输入为 112×112，训练增强在同一 clip 内保持一致。

[models.py](models.py) 保留默认 **R3D-18**，并支持上述六种 backbone，统一输入 `[B,3,T,H,W]`、输出两个类别分数。`--backbone` 选择模型；本组显式使用 `--protocol backbone_v1`。历史入口和检查点保持兼容。[Torchvision 模型说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r3d_18.html)

## 检查数据

以下命令从项目根目录运行。数据解压后，先核对目录、帧数、标签和视频划分。

```bash
python breast-ultrasound/train.py --dataset miccai-buv --check-data
python breast-ultrasound/train.py --dataset whbus --check-data
```

默认从项目根目录下的 `dataset/MICCAI-BUV/` 和 `dataset/WHBUS/` 读取。`--data-root` 可指定其他位置，`--frames-root` 可单独指定包含 `benign/`、`malignant/` 的帧目录。MICCAI-BUV 自动定位实际压缩包中的 `imagenet_vid_train_15frames.json`、`imagenet_vid_val.json`，也兼容成对的 `train.json`、`val.json`。可以传下载目录、`extracted/` 或嵌套的标注目录；多套完整标注存在歧义时会报错。实际结构和划分统计见 [MICCAI-BUV 说明](miccai-buv/README.md)。

## 下载后自动接续

服务器上的 [prepare_and_train.py](prepare_and_train.py) 从原 `.part` 文件继续分段下载。每套数据使用 2 个并发请求，每段 256 KiB，按顺序写入完整前缀，连接中断时从已写入的位置重试。`--download-workers` 和 `--chunk-kib` 可调整并发数与每段大小。

```bash
python -u breast-ultrasound/prepare_and_train.py --device cuda:0
```

每套数据完成后会执行压缩包校验、分阶段解压、视频清单核对、全部帧文件检查，以及全部视频采样张量的解码检查。通过后使用下文的默认配置启动训练。两个数据集并行下载，训练依次使用 GPU 0。

运行记录位于 `breast-ultrasound/artifacts/prepare_and_train/<dataset>/`，其中 `status.json` 表示当前阶段，`data_audit.json` 保存实际数据清单，`training.log` 保存训练日志。缺少 7-Zip 时，MICCAI-BUV 解压使用项目运行目录内的 Linux 便携工具。[7-Zip 官方下载](https://www.7-zip.org/download.html)

## 训练

先安装与服务器 CUDA 匹配的 PyTorch、torchvision，再安装其余依赖。

```bash
python -m pip install -r breast-ultrasound/requirements.txt
python breast-ultrasound/train.py --dataset miccai-buv --device cuda:0
python breast-ultrasound/train.py --dataset whbus --device cuda:0
```

每条训练命令独立运行。WHBUS 自动使用 [configs/whbus_v1.json](configs/whbus_v1.json)：32 帧、batch size 8、主干/分类头学习率 `1e-5`/`1e-4`、5 轮预热与余弦衰减、适度正则化，最多 60 轮并支持早停。后续正式 WHBUS 比较固定使用 seeds 42、43、44，详细规则与命令见 [WHBUS 训练协议](whbus/TRAINING.md)。

MICCAI-BUV 保持原有设置：50 轮、batch size 4、AdamW、学习率和权重衰减各 `1e-4`、余弦学习率衰减、seed 42。CUDA 训练启用 AMP，验证使用 FP32。通过验证 AUC 选模，再按 Macro-F1 和验证损失破同分。验证集只含一个类别时，AUC 保存为 `null`，选模继续比较 Macro-F1 和损失。

首次使用预训练权重时，torchvision 会下载权重。已有官方 Kinetics-400 R3D-18 权重文件时可指定 `--weights-path /path/to/r3d_18.pth`，从头训练可指定 `--weights none`。

## 输出与续训

默认输出分别位于 `breast-ultrasound/runs/miccai-buv/r3d18_seed42/` 和 `breast-ultrasound/runs/whbus/whbus_v1/r3d18_seed42/`，可通过 `--output` 指定目录。旧 WHBUS 基线仍位于 `breast-ultrasound/runs/whbus/r3d18_seed42/`。

| 文件 | 内容 |
| --- | --- |
| `data.json`、`config.json` | 实际视频清单、类别、数据勘误及训练参数 |
| `best.pt` | 最佳轮次的模型权重、指标和配置 |
| `last.pt` | 已完成轮次、模型、优化器、调度器、随机状态及最佳结果，用于恢复训练 |
| `history.csv` | 每轮训练和验证结果 |
| `val_predictions.csv` | 最佳模型的逐视频验证预测和良恶性概率 |
| `summary.json` | 完成状态、最佳轮次和验证指标 |

分类指标包括 Accuracy、AUC、Macro-F1、Balanced Accuracy、Sensitivity、Specificity 和 2×2 混淆矩阵，恶性为阳性。验证集兼用于选模，结果按这一口径报告。

在原命令上追加 `--resume` 即可从同一输出目录的 `last.pt` 恢复，设置自动从已有的 `config.json` 读取。总轮数、输入尺寸、采样帧数、增强、正则化与早停参数必须保持一致，数据清单的指纹也会核对。已因早停完成的 run 不会被继续训练。

```bash
python breast-ultrasound/train.py --dataset whbus --device cuda:0 --resume
```

## 本地验证

```bash
python -m pytest -q breast-ultrasound/tests
```

测试覆盖作者路径映射、短视频采样、MICCAI-BUV 勘误、视频跨划分重复检查，以及合成数据上的真实 R3D-18 训练和断点恢复。
