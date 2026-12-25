# MICCAI-BUV

主实验遵循 [官方划分与实验比较规则](../EXPERIMENT_PROTOCOL.md)：保留作者 JSON 的 train/val 归属，应用作者勘误后固定为 148/37。2026-12-25 已核对服务器 seed 42 的实验清单及准备流程清单，均逐项一致；后续 backbone 和模块对比继续使用这一划分，改变 seed 不重新分组。

服务器项目根目录为 `/mnt/nas/yizheng/ljj/EI/`。本数据集的下载目录相对项目根目录为 `dataset/MICCAI-BUV/`，实际标注与帧文件位于 `dataset/MICCAI-BUV/extracted/`。原始压缩包为 `Miccai 2022 BUV Dataset.7z`，下载和解压已完成。进度与校验记录位于下载目录的 `download_status.json`。[下载与校验记录](../downloads.md)

下载入口相对于本目录为 [../../download_miccai_buv.py](../../download_miccai_buv.py)，本机中转入口为 `../../artifacts/relay_miccai_buv.py`。

## 解压后的格式

2026-12-25 在服务器核实的实际文件结构如下。压缩包内的标注文件名与作者 README 的示例文件名不同。

```text
dataset/MICCAI-BUV/extracted/
├── imagenet_vid_train_15frames.json
├── imagenet_vid_val.json
└── rawframes/
    ├── benign/
    │   └── <video_id>/000000.png, 000001.png, ...
    └── malignant/
        └── <video_id>/000000.png, 000001.png, ...
```

两份 JSON 都包含 `categories`、`videos`、`images`、`annotations`。原始训练清单有 149 个视频、20,768 帧，验证清单有 37 个视频、4,504 帧；`rawframes/` 共 186 个视频目录、25,272 张 PNG。目录类别为良性 74 段、恶性 112 段，尚未应用作者勘误。

[加载器](../dataset.py) 按完整标注对选择文件，同时兼容旧名称 `train.json`、`val.json`。可以传下载目录、`extracted/` 或更深层的标注目录。检测到多份完整标注对或多个候选目录时会报错，避免混用训练与验证文件。原始文件无需重命名。

`images[].file_name` 实际使用 `benign/<video_id>/000000.png` 这类相对路径。加载器将它映射到 `rawframes/`，按视频目录聚合，检查标注帧存在，再按数字顺序读取该目录中的完整帧序列。也支持带 `rawframes/` 前缀的作者路径。视频级良恶性标签取自路径类别，再应用下述勘误。COCO 类别编号为 `1/2`，模型标签固定为良性 `0`、恶性 `1`，检测框保留在原 JSON 中。

文件名中的 `15frames` 不表示每段视频只有 15 帧。当前分类读取使用完整视频，保留 `images` 的全部帧记录，不按 `is_vid_train_frame` 筛选。默认训练时分段随机采样 16 帧，验证时取各段中间帧；灰度帧转换为 RGB 并缩放为 112×112，单个输入张量为 `[3,16,112,112]`。

按作者的 2023-03-25 勘误，加载器排除误标的重复视频 `benign/x66ef02e7f1b9a0ef`，并把 `x63c9ba1377f35bf6`、`x5a1c46ec6377e946`、`2390fbea047347b`、`7a39ab5d4970bf89` 的分类标签统一为恶性。原始帧和 JSON 保留原样，修正应用于分类样本清单。[作者勘误](https://github.com/jhl-Det/CVA-Net#news)

| 划分 | 原始视频数 | 应用勘误后视频数 | 良性 | 恶性 |
| --- | ---: | ---: | ---: | ---: |
| train | 149 | 148 | 58 | 90 |
| val | 37 | 37 | 13 | 24 |

实际分类清单合计使用 185 段视频、25,026 张帧图路径；排除的重复视频占 246 帧。

这四个已知同患者视频中，两段在训练集、两段在验证集。当前保留官方划分，验证结果不能表述为患者独立验证。排除项、改标项、同患者视频归属和实际标注文件路径会写入 `data.json`，准备流程也保存到 `breast-ultrasound/artifacts/prepare_and_train/miccai-buv/data_audit.json`。

[训练入口](../train.py) 的默认数据根目录相对于项目根目录为 `dataset/MICCAI-BUV/`，训练命令和输出说明见 [研究入口](../README.md#训练)。

## 数据检查与训练

在服务器项目根目录下运行快速数据检查，检查目录、标注路径、分类标签和视频跨划分重复。

```bash
/mnt/nas/yizheng/ljj/env/mvi/bin/python breast-ultrasound/train.py \
  --dataset miccai-buv --data-root dataset/MICCAI-BUV/extracted --check-data
```

2026-12-25 的读取适配已通过标注与全部帧路径检查，并从训练/验证、良性/恶性这四组中分别选择最短和最长视频，共 8 段，检查实际解码、有限数值和 `[3,16,112,112]` 输入形状，结果均通过。本地 31 项回归测试通过。压缩包解压时已通过 CRC，本次就绪结论基于路径核对与抽样解码，额外的全量 PNG 扫描已停止。

检查范围写入 `breast-ultrasound/artifacts/prepare_and_train/miccai-buv/status.json`，其中 `validation_mode=annotation_paths_and_sampled_clips`、`full_frame_check=false`；状态为 `ready` 表示这一级别的数据检查通过。详细抽样记录位于 `breast-ultrasound/artifacts/miccai-loader-fix/validation.json`。

下载准备脚本 `prepare_and_train.py` 还包含逐帧与逐视频的完整检查。后续直接使用下方 `train.py` 命令训练，会复核标注、路径和划分，并按训练采样读取帧。

后续使用现有 R3D-18 配置训练。

```bash
TORCH_HOME=breast-ultrasound/artifacts/torch \
  /mnt/nas/yizheng/ljj/env/mvi/bin/python breast-ultrasound/train.py \
  --dataset miccai-buv --data-root dataset/MICCAI-BUV/extracted --device cuda:0
```

默认保留 16 帧、50 轮、batch size 4、seed 42 的配置，输出位于 `breast-ultrasound/runs/miccai-buv/r3d18_seed42/`。
