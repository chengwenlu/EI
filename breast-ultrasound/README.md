# 乳腺超声视频研究

本研究使用 **MICCAI-BUV 和 WHBUS**。本地研究目录以 `F:/project/ei/` 为基准，原始数据目录以服务器项目根目录 `/mnt/nas/yizheng/ljj/EI/` 为基准。

| 数据集 | 本地研究相对路径 | 服务器数据相对路径 |
| --- | --- | --- |
| MICCAI-BUV | [breast-ultrasound/miccai-buv/](miccai-buv/README.md) | `dataset/MICCAI-BUV/` |
| WHBUS | [breast-ultrasound/whbus/](whbus/README.md) | `dataset/WHBUS/` |

下载脚本相对于本目录分别是 [../download_miccai_buv.py](../download_miccai_buv.py) 和 [../download_whbus.py](../download_whbus.py)。下载进度位于各自服务器数据目录的 `download_status.json`。

下载方式见 [下载与校验记录](downloads.md)，可复用代码见 [AHU 归档](../archive/ahu-2025/README.md#可复用代码)。
