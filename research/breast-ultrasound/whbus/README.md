# WHBUS

服务器数据位置为 `/mnt/nas/yizheng/ljj/EI/dataset/WHBUS/`。原始文件为 `buvimgs.zip`、`tsm_train.txt`、`tsm_val.txt`。现有下载方式记录为服务器通过反向代理续传，进度和校验写在数据目录的 `download_status.json`。 [下载与校验记录](../../../docs/dataset_downloads.md)

可部署的下载入口见 [download_whbus.py](../../../download_whbus.py)。该入口包含 ZIP 校验及两个官方清单的格式校验。

## 开始实验前

1. 核对 ZIP 校验和解压目录，再把官方清单中的原作者路径映射到实际视频位置。
2. 确认清单的标签编码、样本单位和类别分布，核对训练与验证清单在视频层面的对应关系。
3. 检查跨划分重复视频或帧。有可靠患者标识时，再核对同一患者是否跨划分。
