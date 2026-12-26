# WHBUS

服务器数据位置为 `/mnt/nas/yizheng/ljj/EI/dataset/WHBUS/`。原始文件为 `buvimgs.zip`、`tsm_train.txt`、`tsm_val.txt`。数据已完整下载、校验并解压到 `buvimgs/`，R3D-18 基线已完成 50 轮训练，见 [实验结果与论文对比](results.md)。历史下载方式见 [下载与校验记录](../downloads.md)。

下载入口相对于本目录为 [../../download_whbus.py](../../download_whbus.py)。该入口包含 ZIP 校验及两个官方清单的格式校验。

**WHBUS 训练配置最终版**保存在 [whbus_final.json](../configs/whbus_final.json)。根据 [TSM-ResNet50 输入三折实验](INPUT_STUDY.md)，确定使用 **32 帧、224×224、batch 4**。每轮按验证 ACC 选模。历史 WHBUS 基线见 [whbus_v1 训练协议](TRAINING.md)。

whbus_v1 的三个 seed 已完成：平均 AUC 为 88.33% ± 2.28%，准确率为 76.58% ± 5.63%。新配置的综合表现与比较限制见 [三 seed 结果评估](results_whbus_v1.md)。

## 学习率实验

固定最终版的输入、训练参数与 ACC 规则，对比三档主干和分类头峰值学习率。三折划分和 seed 42 沿用输入实验。对照档复用已完成的三折，低档、高档各新增三项训练。

| 档位 | 主干学习率 | 分类头学习率 |
| --- | ---: | ---: |
| 低 | 5e-6 | 5e-5 |
| 对照 | 1e-5 | 1e-4 |
| 高 | 3e-5 | 3e-4 |

实验按三折平均 ACC 排序，同分比较 Macro-F1、AUC。完全相同时沿用对照档。最终版文件中的学习率当前是对照值，待三折比较完成后确认。

```bash
python -u breast-ultrasound/run_whbus_lr_cv.py --devices 2 3 0 1 --parallel 2 --code-commit "$(git rev-parse HEAD)"
```

队列在空闲 GPU 上最多并行跑两项。进度和结果分别记录在 `breast-ultrasound/artifacts/whbus_lr_v1/status.json` 和同目录的 `lr_results.csv`。新检查点位于 `breast-ultrasound/runs/whbus/whbus_lr_v1/`。

## 解压后的格式

压缩包内直接包含 `benign/`、`malignant/` 和六位数字 PNG 帧名。服务器实际将两个类别目录解压到 `buvimgs/` 子目录。加载器也支持类别目录直接位于 WHBUS 数据目录的布局。

```text
WHBUS/
├── tsm_train.txt
├── tsm_val.txt
└── buvimgs/
    ├── benign/<video_id>/000000.png
    └── malignant/<video_id>/000000.png
```

每行清单的格式为 `视频目录 帧数 标签`。加载器从作者绝对路径中的 `buvimgs/` 之后提取视频相对路径，并检查实际图片数量和清单帧数。当前原始清单包含 147 个训练视频、37 个验证视频，分别为良性 81/20 个、恶性 66/17 个。

发布入口见 [SAG-Net 官方仓库](https://github.com/imzhangyd/SAG-Net)。[训练入口](../train.py) 的默认数据根目录相对于项目根目录为 `dataset/WHBUS/`，训练命令和输出说明见 [研究入口](../README.md#训练)。

## 开始实验前

1. 核对 ZIP 校验和解压目录，再把官方清单中的原作者路径映射到实际视频位置。
2. 确认清单的标签编码、样本单位和类别分布，核对训练与验证清单在视频层面的对应关系。
3. 检查跨划分重复视频或帧。有可靠患者标识时，再核对同一患者是否跨划分。
