# 乳腺超声视频研究

MICCAI-BUV 和 WHBUS 各用自己的数据入口、索引、划分和实验记录。服务器数据目录和下载方式见 [两套数据的下载与校验记录](../../docs/dataset_downloads.md)。

| 数据集 | 研究入口 | 服务器数据位置 |
| --- | --- | --- |
| MICCAI-BUV | [MICCAI-BUV](miccai-buv/README.md) | `dataset/MICCAI-BUV/` |
| WHBUS | [WHBUS](whbus/README.md) | `dataset/WHBUS/` |

研究从核对视频、标签和划分开始。先记录每套数据的样本单位、类别分布和官方划分，再根据实际元数据检查同一视频、患者或重复帧是否跨划分。需要沿用帧编码、训练或扰动评估时，可从 [AHU 可复用代码清单](../../archive/ahu-2025/README.md#可复用代码) 定位。
