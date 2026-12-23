# WHBUS

服务器数据位置为 `/mnt/nas/yizheng/ljj/EI/dataset/WHBUS/`。原始文件为 `buvimgs.zip`、`tsm_train.txt`、`tsm_val.txt`。现有下载方式记录为服务器通过反向代理续传，进度和校验写在数据目录的 `download_status.json`。 [下载与校验记录](../downloads.md)

下载入口相对于本目录为 [../../download_whbus.py](../../download_whbus.py)。该入口包含 ZIP 校验及两个官方清单的格式校验。

## 解压后的格式

已从下载中的 ZIP 文件头核对，压缩包内直接包含 `benign/`、`malignant/` 和六位数字 PNG 帧名。可直接解压到 WHBUS 数据目录，或将两个类别目录放进 `buvimgs/` 子目录，两种布局均支持。

```text
WHBUS/
├── tsm_train.txt
├── tsm_val.txt
├── benign/<video_id>/000000.png
└── malignant/<video_id>/000000.png
```

每行清单的格式为 `视频目录 帧数 标签`。加载器从作者绝对路径中的 `buvimgs/` 之后提取视频相对路径，并检查实际图片数量和清单帧数。当前原始清单包含 147 个训练视频、37 个验证视频，分别为良性 81/20 个、恶性 66/17 个。

发布入口见 [SAG-Net 官方仓库](https://github.com/imzhangyd/SAG-Net)。[训练入口](../train.py) 的默认数据根目录相对于项目根目录为 `dataset/WHBUS/`，训练命令和输出说明见 [研究入口](../README.md#训练)。

## 开始实验前

1. 核对 ZIP 校验和解压目录，再把官方清单中的原作者路径映射到实际视频位置。
2. 确认清单的标签编码、样本单位和类别分布，核对训练与验证清单在视频层面的对应关系。
3. 检查跨划分重复视频或帧。有可靠患者标识时，再核对同一患者是否跨划分。
