# MICCAI-BUV

服务器数据位置为 `/mnt/nas/yizheng/ljj/EI/dataset/MICCAI-BUV/`，原始压缩包为 `Miccai 2022 BUV Dataset.7z`。现有下载方式记录为由本机通过 SSH 中转至服务器，进度和校验写在数据目录的 `download_status.json`。 [下载与校验记录](../../../docs/dataset_downloads.md)

可部署的下载入口见 [download_miccai_buv.py](../../../download_miccai_buv.py)。本机中转入口为 `artifacts/relay_miccai_buv.py`，运行记录保存在本地忽略目录。

## 开始实验前

1. 核对压缩包的校验层级及解压后的目录结构。按作者发布记录核查重复视频与标签勘误。
2. 确认视频标识、标签定义和可用的患者标识，统计各类别和各划分的独立视频数。
3. 核对官方划分及跨划分重复样本，记录最终使用的清单和划分依据。
