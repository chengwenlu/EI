# AHU 会议论文项目交接

最新服务器进度核查至 **2026-12-23 16:16（UTC+8）**。新会话先读本文件，优先看“现在的阶段与下一步”，需要核对数字或修改代码时再打开对应文件。本文件是带时间的交接快照；读取后先核对服务器实时状态。

**当前摘要：V3 已在服务器启动，30 项训练完成 15 项，第 16 项正在运行，配套评估完成 6/12 项。当前 SSH 入口为 `yizheng@5.tcp.cpolar.cn:10073`。下一步是检查现有串行队列并汇总结果。**

## 论文目标

计划写一篇实验规模适中的 EI 会议论文，候选为 ICBEA 2027 和 ICBCB 2027，优先考虑 ICBEA。暂定题目《超声视频分类中的重复帧扰动与注意力校正》。数据范围已定为 AHU-2025，其他数据集的下载计划已取消。训练在 A6000-2 上进行，本轮 V3 实验按串行队列运行。

- **任务**是用多帧超声图像预测每个样本的异常类别。沿用 AHU 官方 RViT 代码的 13 类单标签定义，多个标签的样本以首个标签作为训练目标。
- **问题**是外观相似的帧可能重复提供同一条分类证据。平均池化和普通注意力按帧聚合，同一内容被多次采到后可能累积较大的总权重，改变样本预测。研究需要分别检查自然高相似帧有多普遍、重复内容是否改变预测，以及校正后分类是否更稳或更准。
- **方法贡献**是在现有分类模型的聚合位置加入一个轻量模块。V1 在注意力归一化前用重复度校正分数；V2 尝试相似帧分组；当前 V3 在 Maxsoft 的软反向中加入视觉与分类一致性共同决定的重复度校正。目标是**降低人工重复帧造成的预测翻转，同时提升常规分类**；两项收益需要分别由实验支持。

## V1 模块与早期实验背景

模块名为**分类一致性引导的冗余校正注意力**，代码类为 `RedundancyAwarePooling`。ResNet-18 提取帧特征，普通注意力评分器得到每帧重要性分数 `s_i`。两帧特征的余弦相似度经过默认阈值 0.90 映射，再乘以共享分类头输出的帧级类别概率之间的余弦相似度。对每帧的有效配对求和并加 1 得到重复度 `d_i`，随后用 `softmax(s_i - λ·log(d_i))` 聚合有效帧。校正强度 `λ` 初始为 0.5，是唯一新增的可学习参数。帧级类别概率来自样本级监督，用来估计两帧是否在提供相似的分类证据。

模块可用配置关闭分类一致性，或将 `λ` 固定为指定值，用于复核各部分贡献。现有相关工作线索包括病理实例去冗余的 [AGDR-MIL](https://www.sciencedirect.com/science/article/abs/pii/S1746809426001801) 和采用差异引导关键帧选择的超声视频分类方法 [DG-MFM](https://pubmed.ncbi.nlm.nih.gov/43013927/)。[模块说明与消融配置](docs/redundancy_attention.md)

## 已完成的实验

第一轮实验已全部完成。有效样本共 1,621 个，原索引固定为 1,296 训练、325 验证，划分种子为 42。三组主实验共用 ImageNet 预训练 ResNet-18、224×224 输入、最多 8 帧和 50 轮训练。服务器已生成帧相似度报告，三个模型均完成训练和重复帧测试。以下常规分类结果按原协议取验证 Top-3 选出的检查点，三个模型均为第 4 轮。

| 模型 | Top-1 | Top-3 | Macro-F1 |
| --- | ---: | ---: | ---: |
| 平均池化 | 36.62% | 71.08% | 21.30% |
| 普通注意力 | 37.85% | 71.38% | 20.10% |
| 冗余校正注意力 | 36.62% | 71.38% | 19.62% |

- **自然帧相似性确实存在。** 在 1,572 个多帧样本中，以 SSIM ≥ 0.90 为阈值，序列检查看到 1,234 个样本（78.50%）至少有一对高相似帧，每个样本最多检查 64 帧。按模型的最多 8 帧采样统计，仍有 347 个样本（22.07%）达到该条件。SSIM 衡量图像结构相似度。
- **重复帧扰动下，模块的预测更稳定。** 对同一批 325 个验证样本，在各自原始输入上追加同一锚点帧的 8 个副本。普通注意力有 44 个样本改变首选类别，模块组有 25 个，翻转率由 13.54% 降至 7.69%。人工追加 1、2、4 个副本时，模块组翻转率也较低。翻转率衡量预测是否改变，分类正误另看 Top-1、Top-3 和 Macro-F1。
- **常规分类提升仍待验证。** 总体验证 Top-3 与普通注意力持平，Top-1 和 Macro-F1 略低。在实际输入含高相似帧对的 68 个验证样本中，模块 Top-3 为 75.00%，普通注意力为 77.94%。自然高相似帧对分类的影响仍待同一视频的受控对照。
- **训练优化已做初试。** 原三组在前几轮选出最佳权重，之后训练损失继续下降而验证损失整体上升。两组普通注意力试验都已按规则早停。全冻结的验证 Top-1 为 37.85%，分阶段微调 `layer4` 为 38.15%，选模口径为 Top-1，属于训练配置探索。
- **早期评估协议存在局限。** 原划分跨训练和验证集合发现 201 个完全相同的帧哈希，涉及 10 个训练样本和 6 个验证样本。后续多主干与 V3 实验已改用分组索引，跨划分完全相同帧哈希数为 0。验证集仍兼用于选模和报告，结果不能当作独立测试集结论。

## 现在的阶段与下一步

**V3 已实现、验证并部署，当前处于服务器串行实验阶段。** 部署版本为 `74be94f`。Python 3.8.20 配套环境与 Python 3.12 均通过 167 项测试，1 项 CUDA 专项因本机设备不可用而跳过；服务器随后通过两个主干的 CUDA AMP 前向、反向与精确复制检查。用户已授权 Git 拉取同步代码并启动队列。

V3 使用 Maxsoft 的逐类最大值前向，在软反向中加入停止梯度的重复度校正。密度由帧特征的视觉亲和度与帧类别概率的一致性共同计算，默认 `beta=1`、校正强度 `1`、视觉阈值 `0.90`。精确复制稳定性由最大值前向提供；相对原 Maxsoft 的分类收益才是重复度校正需要额外验证的部分。[V3 机制与运行说明](docs/v3.md)

| 核查项 | 2026-12-23 16:16 的状态 |
| --- | --- |
| 训练总数 | 30 项：15 已完成、1 正在运行、14 待运行 |
| 配套评估 | 12 项：6 已完成，其余随训练分组完成后执行 |
| 当前训练 | `mambaout_tiny/seed43/attention`，第 1/50 轮，已推进至 24/162 批次 |
| 已完成分组 | seed 42 的两个主干全部 10 项；seed 43 的 ResNet-18 全部 5 项 |
| 运行状态 | 串行启动器与训练子进程均存在，训练日志持续更新，GPU 0 占用约 8 GB，已记录状态中无失败项 |
| 主输出目录 | `/mnt/nas/yizheng/ljj/EI/runs/ahu_v3` |
| 启动器日志 | `/mnt/nas/yizheng/ljj/EI/reports/ahu_v3_launcher.log` |

1. **上一轮 18 项训练和 10 项评估已完成。** 去跨划分精确重复的索引仍为 1,296/325。V1 的常规 Top-1 在八个主干上五升、一平、两降，最高为 MambaOut-Tiny + V1 的 43.08%。V2 在两个先导主干上实现精确复制零翻转，常规 Top-1 一降一平，未达到双目标。[八主干结果](reports/ahu_multibackbone_review_20261222/report.md)
2. **V3 对照设计已固定。** ResNet-18 和 MambaOut-Tiny，各比较普通注意力 `attention`、V1 `v1`、原 Maxsoft `maxsoft`、视觉重复度校正 `maxsoft_visual`、完整 V3 `v3`，训练种子为 42/43/44，共 30 项。各组共用固定的分组划分、最多 8 帧、224×224、batch size 8、ImageNet 预训练、50 轮全量微调、AdamW、学习率和权重衰减均为 `1e-4`、余弦衰减；按验证 Top-1 选模，再按 Macro-F1 和损失破同分。
3. **数据与评估输入保持固定。** 分组索引来自 `artifacts/ahu_grouped_seed42.json`，自然帧清单来自 `runs/ahu_multibackbone_seed42/natural_frame_pairs.json`，含 151 个配对样本。V3 输出目录内已有 `manifest.json` 与 `natural_frame_pairs.json` 快照。三个训练种子改变初始化和训练随机性，训练/验证样本集合不变。
4. **继续时先核查现有队列。** 读取 `runs/ahu_v3/status.json`，分别统计 `training` 和 `evaluations` 的状态；核对 `artifacts/ahu_v3_runtime/launcher.pid` 对应的实际命令行、训练子进程、日志和 GPU 状态。训练结果位于 `models/<backbone>/seed<seed>/<variant>/attempt-001/`，评估位于 `evaluations/<backbone>/seed<seed>/<protocol>/attempt-001/`。训练中的轮数从相邻的 `attempt-001.log` 或 `history.csv` 核对，最终 `training_summary.json` 尚未出现不代表任务失败。重启前先确认原队列已停止及停止原因，保留已有输出，按脚本的 `--resume` 规则恢复。
5. **完成后汇总双目标。** 读取 `results.csv`、`summary.json` 和各项原始评估，比较完整 V3 与普通注意力、V1、原 Maxsoft 的 Top-1、Top-3、Macro-F1，报告三个种子的均值、标准差与同种子差值；同时检查追加 1/2/4/8 个副本的预测翻转率、正确转错误率，以及 151 例自然帧配对结果。当前只有部分种子完成，尚不能认定 V3 达到了双目标，也不能把精确复制零翻转单独视作密度校正的贡献。

服务器使用 `mvi` 的 Python 3.8.20、PyTorch 2.4.1+cu118、torchvision 0.19.1。当前队列通过 `PYTHONPATH` 指向 `artifacts/ahu_multibackbone_runtime/timm-1.0.11-py3-none-any.whl`，复用 `artifacts/ahu_multibackbone_runtime/hf_cache` 并设置 `HF_HUB_OFFLINE=1`。接续时保留这套已验证的依赖路径与缓存；全局环境中的 timm 版本不同。启动器 PID 文件在 `artifacts/ahu_v3_runtime/launcher.pid`，GPU 自检记录在同目录 `gpu_preflight.json`。本轮只占用 GPU 0，每次运行一个训练或评估子进程。

## 按需查看的文件

- **完整结果**见 [实验核查报告](reports/completed_experiment_review/analysis/report.md)，与其同目录的 `model_comparison.csv`、`repetition_comparison.csv` 和 `validation_subgroups.csv` 对应主表、复制实验和自然相似帧子组。服务器原始任务目录为 `reports/ahu_20261219_150513`、`reports/ahu_redundancy_20261220_002450` 和 `reports/ahu_recipe_20261220_051009`，训练目录在 `runs/` 下使用相同任务名。
- **改代码或复跑**时，模块在 [ahu/models.py](ahu/models.py)，配置在 [configs/redundancy_attention.yaml](configs/redundancy_attention.yaml)。使用 `prepare_data.py` 生成索引，`train.py` 训练，`evaluate.py` 评估，`analyze_redundancy.py data` 统计相似度，`analyze_redundancy.py predictions` 执行重复帧推理。服务器项目下的原索引为 `artifacts/ahu_manifest.json`，重复帧记录为 `reports/redundancy/cross_sample_duplicates.json`。[项目运行说明](readme.md)
- **服务器**最近验证的 SSH 入口为 `yizheng@5.tcp.cpolar.cn`，端口 **`10073`**，主机为 A6000-2（2026-12-23 已核对）。项目目录为 `/mnt/nas/yizheng/ljj/EI`，解释器为 `/mnt/nas/yizheng/ljj/env/mvi/bin/python`，数据位于项目下的 `dataset/AHU-2025/Processed Data`。本地连接配置保存在 `artifacts/server-connection.md`，主机密钥保存在 `artifacts/ahu-ssh-known-hosts`，只在需要连接时按保存的配置使用。可使用本地助手 `python artifacts/ahu_remote.py --command "hostname"` 核对连接；助手支持 `--command-file` 执行多行只读检查。连接配置含凭据，保存在本地忽略目录，不能提交到 Git 或复制到报告中。
