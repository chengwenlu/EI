# AHU-2025 实验归档

**本阶段研究于 2026-12-24 00:43（UTC+8）结束，服务器 V3 队列已停止。** 这一阶段尝试用重复帧校正改善超声视频分类。分类收益随方法、主干和训练种子变化，当前结果尚未支持稳定提升的结论。

## 做过的尝试

| 尝试 | 做法 | 主要结果 |
| --- | --- | --- |
| 基线与 V1 | 比较平均池化、普通注意力，以及根据视觉和分类一致性校正重复度的注意力。 | 首轮追加 8 份同帧副本时，V1 翻转率由普通注意力的 13.54% 降至 7.69%。常规 Top-3 持平，Top-1 和 Macro-F1 较低。 |
| 训练配置 | 尝试冻结主干，以及先冻结、再微调最后一层。 | 普通注意力的验证 Top-1 分别为 37.85% 和 38.15%，属于训练配置探索。 |
| 八主干与 V2 | 在分组去重划分上复核 V1，并在两个主干上尝试相似帧分组。 | V1 的常规 Top-1 五升、一平、两降，最高为 MambaOut-Tiny 的 43.08%。V2 实现精确复制零翻转，常规 Top-1 一降一平。 |
| V3 | 比较原 Maxsoft、仅视觉校正、视觉与分类一致性联合校正，训练种子为 42、43、44。 | 已评估的四个分组中，完整 V3 相对原 Maxsoft 的常规 Top-1 一升三降。三种 Maxsoft 变体均记录到精确复制零翻转。 |

首轮以验证 Top-3 选模，原划分发现 201 个跨训练/验证的精确帧哈希。八主干与 V3 使用分组划分，跨划分精确帧哈希数为 0。各轮均为 1,296 例训练、325 例验证，验证集兼用于选模。

## 最后保留的结果

- [首轮分类结果](results/first_round_classification.csv)、[复制帧结果](results/first_round_repetition.csv) 和 [验证子组结果](results/first_round_validation_subgroups.csv)。
- [八主干模型对照](results/multibackbone_model_comparison.csv)。
- [V3 结果表](results/v3_results.csv) 和 [结束记录](results/v3_snapshot.json)，保存了已完成的 8 项评估，共 140 行。评估覆盖两个主干的 seed 42、43。

下表为完整 V3 减去同种子原 Maxsoft 的常规分类差值，单位为百分点。

| 主干 | 训练种子 | Δ Top-1 | Δ Top-3 | Δ Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 42 | −2.77 | 0.00 | −1.69 |
| ResNet-18 | 43 | +1.85 | +1.54 | +2.54 |
| MambaOut-Tiny | 42 | −1.54 | −3.69 | +2.33 |
| MambaOut-Tiny | 43 | −1.85 | −0.92 | −3.65 |

在 151 例同视频真实帧配对中，两个种子的平均翻转率，ResNet-18 从原 Maxsoft 的 25.17% 到 V3 的 25.83%，MambaOut-Tiny 从 16.23% 到 18.54%。翻转率描述首选类别的变化，分类表现还取决于改判是否正确。自然帧替换也可能改变视角和分类证据。

停止时完成训练 **21/30** 项、评估 **8/12** 项。ResNet-18 的 seed 44 V1 被中断，其余待运行项随队列结束。服务器原始产物位于 `/mnt/nas/yizheng/ljj/EI/runs/ahu_v3`。

## 可复用代码

| 用途 | 文件 |
| --- | --- |
| 帧主干与聚合 | [backbones.py](ahu/backbones.py)、[models.py](ahu/models.py) |
| 训练、评估和断点续跑 | [engine.py](ahu/engine.py)、[train.py](train.py)、[evaluate.py](evaluate.py) |
| 分组去重与帧相似度 | [metadata.py](ahu/metadata.py)、[redundancy.py](ahu/redundancy.py) |
| 人工重复与自然帧对照 | [robustness.py](ahu/robustness.py)、[natural.py](ahu/natural.py)、[metrics.py](ahu/metrics.py) |

代码、配置、测试和依赖清单已整体移入本目录，运行命令时以本目录为工作目录。接入新数据前需要适配类别、样本标识和划分。

本地 AHU 数据位于 `dataset/AHU-2025/`，相关索引和旧运行辅助文件位于 `artifacts/`，旧报告位于 `reports/`。这些本地资料集中在本归档目录，Git 继续忽略原数据和运行产物。
