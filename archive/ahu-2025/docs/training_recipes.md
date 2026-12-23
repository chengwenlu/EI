# 普通注意力训练配置对照

两组配置用于检查冻结和小学习率微调对 AHU 验证表现的影响。两组使用普通注意力、ImageNet ResNet-18、8 帧输入、224×224 图像、batch size 8 和 seed 42。数据索引继续使用已保存的 80% 训练、20% 验证划分。

## 配置

| 设置 | attention_frozen.yaml | attention_finetune.yaml |
| --- | --- | --- |
| 编码器 | 全程冻结 | 前 3 轮冻结，第 4 轮起微调 layer4 |
| 注意力与分类头学习率 | 3e-4 起，余弦衰减 | 前 3 轮 3e-4，之后从 1e-4 余弦衰减 |
| layer4 学习率 | 0 | 第 4 轮起从 1e-5 余弦衰减 |
| BatchNorm | 固定运行统计量 | 固定运行统计量 |
| Dropout | 聚合特征后 0.2 | 聚合特征后 0.2 |
| AdamW weight decay | 1e-3 | 1e-3 |
| 最多轮数 | 30 | 30 |
| 早停 | 验证 Top-1 连续 8 轮无严格提高 | 相同 |

增强在训练样本内共享同一组参数，包括 ±5° 旋转、亮度系数 0.9–1.1 和对比度系数 0.9–1.1。参数由 seed、样本 ID 和 epoch 确定，帧采样使用独立随机数流。验证使用固定帧采样和确定性预处理。

冻结阶段编码器使用 eval 模式。微调阶段仅 layer4 开启训练模式，BatchNorm 保持 eval，其他编码层继续冻结。注意力、分类头及 Dropout 使用训练模式。

## 运行

在项目根目录执行，每条命令启动一项训练。可以分别指定两张空闲 GPU。

```bash
python -u train.py --config configs/attention_frozen.yaml --device cuda:0
```

```bash
python -u train.py --config configs/attention_finetune.yaml --device cuda:1
```

输出默认分别位于 `runs/attention_frozen_seed42` 和 `runs/attention_finetune_seed42`。重复实验时通过 `--output` 指定新的目录。服务器使用代码快照时，需传入数据、索引和输出的绝对路径。

## 保存与恢复

- `best.pt` 按配置的 `selection_metric` 选取，两组新配置均为 Top-1。同分依次比较 Macro-F1 和验证损失。
- `best_top1.pt` 和 `best_top3.pt` 分别保存对应指标的最佳权重，同分规则一致。
- `metrics.json`、`predictions.csv` 和混淆矩阵对应 `best.pt`。
- `last.pt` 保存最近完成轮次的模型、优化器、调度器、随机数状态、两个选模分数及早停计数。
- `history.csv` 逐轮记录训练损失、验证损失、Top-1/3/5、Macro-F1、分类头学习率、编码器学习率和阶段。
- `training_summary.json` 保存当前轮次、选模指标、最佳轮次、早停计数及运行状态。

Top-1 相同时，Macro-F1 或损失改善可以更新最佳权重。早停计数按 Top-1 是否严格提高计算。

```bash
python -u train.py --resume runs/attention_finetune_seed42/last.pt
```

恢复沿用保存的训练配置和增强设置，学习率分组及阶段会继续衔接。旧配置的默认行为仍是全量微调、Top-3 选模和训练到配置的总轮数。旧权重可直接评估。恢复旧格式训练状态后，新增的次要指标检查点从恢复后的轮次开始跟踪。

## 结果判断

先比较两组验证 Top-1、Macro-F1 和验证损失随轮次的变化，再确定后续模型对照采用的训练配置。训练时启用增强和 Dropout，验证损失可能低于训练损失。泛化表现仍需依据固定验证样本的实际结果判断。

这两组配置改变了多个训练设置，属于训练配方探索。模块效果实验需让平均池化、普通注意力和冗余注意力共用选定配方，并记录各自结果。当前结果用于同一验证集上的配置比较。
