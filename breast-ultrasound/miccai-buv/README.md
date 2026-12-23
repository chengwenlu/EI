# MICCAI-BUV

服务器数据位置为 `/mnt/nas/yizheng/ljj/EI/dataset/MICCAI-BUV/`，原始压缩包为 `Miccai 2022 BUV Dataset.7z`。现有下载方式记录为由本机通过 SSH 中转至服务器，进度和校验写在数据目录的 `download_status.json`。 [下载与校验记录](../downloads.md)

下载入口相对于本目录为 [../../download_miccai_buv.py](../../download_miccai_buv.py)，本机中转入口为 `../../artifacts/relay_miccai_buv.py`。

## 解压后的格式

官方数据入口包含以下结构，外层目录名称可随解压位置变化。

```text
miccai_buv/
├── train.json
├── val.json
└── rawframes/
    ├── benign/<video_id>/000000.png
    └── malignant/<video_id>/000000.png
```

加载器读取 COCO 格式的 `images[].file_name`，按帧的上一级目录聚合为视频，再读取该目录中的完整帧序列。良恶性分类标签来自路径中的 `benign/` 或 `malignant/`。检测框保存在原标注中。[官方格式与加载代码](https://github.com/jhl-Det/CVA-Net/blob/main/datasets/coco.py)

按作者的 2023-03-25 勘误，加载器排除误标的重复视频 `benign/x66ef02e7f1b9a0ef`，并把 `x63c9ba1377f35bf6`、`x5a1c46ec6377e946`、`2390fbea047347b`、`7a39ab5d4970bf89` 的分类标签统一为恶性。排除项、改标项以及这四个同患者视频在各划分中的归属记录在训练输出的 `data.json` 中。[作者勘误](https://github.com/jhl-Det/CVA-Net#news)

[训练入口](../train.py) 的默认数据根目录相对于项目根目录为 `dataset/MICCAI-BUV/`，训练命令和输出说明见 [研究入口](../README.md#训练)。

## 开始实验前

1. 核对压缩包的校验层级及解压后的目录结构。按作者发布记录核查重复视频与标签勘误。
2. 确认视频标识、标签定义和可用的患者标识，统计各类别和各划分的独立视频数。
3. 核对官方划分及跨划分重复样本，记录最终使用的清单和划分依据。
