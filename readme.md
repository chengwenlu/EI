# AHU 分类实验框架

用于 AHU-2025 Processed Data 的样本级异常分类。支持八种帧主干、平均池化、普通注意力、冗余校正注意力和帧组注意力，以及帧相似度分析、人工重复帧和自然相似帧对照。

训练、评估、数据准备和分析均通过独立命令启动。导入模块或执行 `--help` 不会训练模型。

## 研究入口

- [AHU-2025 实验归档](archive/ahu-2025/README.md) 收录 V1–V3 结论、主要结果表和可复用代码。
- [乳腺超声视频研究](research/breast-ultrasound/README.md) 包含 MICCAI-BUV 与 WHBUS 的数据入口。

## 实验口径

- 采用[官方 RViT 数据加载代码](https://github.com/Bean-Young/AHU-Database/blob/main/RViT-main/dataset/data_loader.py)的 13 类单标签规则。`1016_Inflammation,Injury` 的分类目标为 `Inflammation`，完整标签同时保存在索引中。
- 类别顺序固定为 `Tumor, Cyst, Inflammation, Stone, Nodule, Injury, Calcification, Occupancy, Hernia, Vascular, Polyp, Ectopic, Anomalies`，从 0 开始编号。
- 原基线沿用官方代码的 80%/20% 样本级随机划分，默认 seed 42。八主干对照使用相同划分比例，将共享精确重复帧的样本归到同一侧。
- 指标包括 Top-1、Top-3、Top-5、Macro-F1、各类 precision/recall/F1/support 和混淆矩阵。Macro-F1 固定包含全部 13 类，缺失类别计 0 并另外列出。
- 原基线以验证 Top-3 选模，八主干对照以验证 Top-1 选模。同分时依次比较 Macro-F1、验证损失。此处的分类指标均为验证集结果。

[AHU 原论文](https://doi.org/10.1038/s41597-025-04464-4)的技术验证使用 RViT。本框架采用逐帧编码、8 帧采样和不同聚合方式，主结果在同一划分和配置下配对比较。

## 目录

```text
ahu/
  constants.py        官方类别顺序
  environment.py      入口依赖检查、版本检查和推理自检
  runtime.py          初始化兼容处理与即时阶段日志
  metadata.py         样本解析、噪声过滤、固定划分与采样
  dataset.py          JPG 加载、归一化、有效帧掩码
  models.py           ResNet-18 与两个聚合基线
  engine.py           训练、检查点和推理
  metrics.py          分类指标与结果导出
  redundancy.py      图像重复、SSIM 和可视化
  robustness.py      检查点重复帧实验
configs/baseline.yaml
prepare_data.py
train.py
evaluate.py
analyze_redundancy.py
check_environment.py
tests/
requirements.txt
requirements-dev.txt
```

数据默认放在 `dataset/AHU-2025/Processed Data`。配置和命令中的相对路径均相对于项目根目录解析，绝对路径可以直接指向服务器上的数据目录。Windows 虚拟环境无需上传，服务器重新创建环境。

## 服务器环境

运行环境支持 Python 3.8 及以上。新建环境时，可根据服务器 CUDA 和驱动安装配套的 PyTorch、torchvision，再安装项目依赖。[PyTorch 安装页面](https://pytorch.org/get-started/locally/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

现有 `mvi` 环境包含 Python 3.8.20、PyTorch 2.4.1+cu118、torchvision 0.19.1+cu118、NumPy 1.24.1、scikit-learn 1.3.2、Matplotlib 3.7.5 和 Pillow 10.2.0。该环境的科学计算依赖记录在 `requirements-server.txt`，其中补充了 SSIM 分析需要的 scikit-image 0.21.0。

```bash
python -m pip install -r requirements-server.txt
python -u check_environment.py --smoke --device cuda:0 --json reports/environment.json
```

`check_environment.py` 逐项打印检查开始、结果和耗时，汇总包版本、实际导入异常和所有实验模块的导入结果。它先在独立子进程中检查训练、评估和分析命令的初始化路径，随后检查当前进程中的依赖与模块。每个启动检查默认限时 90 秒，可通过 `--startup-timeout` 调整。`--smoke` 还检查 Pillow 图像处理、SSIM、无界面 PNG 绘图、五种 ResNet-18 聚合方式的前向计算、NumPy 转换、指标、检查点加载，以及优化器和混合精度组件的初始化。检查使用合成输入和随机权重。`--device cuda:0` 会验证 GPU 0 推理，CPU 环境可使用 `--device cpu`。

可通过 `--profile prepare`、`--profile data`、`--profile plot`、`--profile train`、`--profile evaluate` 或 `--profile predictions` 检查单个入口。默认 `all` 检查所有运行依赖。各实验入口也会在导入其功能模块前汇总缺少的直接依赖，并显示安装命令。

服务器的 `mvi` 环境已验证先加载 PyTorch 后，NumPy、Matplotlib 和模型前向计算能够完成。训练、评估和重复帧推理采用这一加载顺序。数据分析与补图在检测到已安装 PyTorch 时预先加载它，未安装 PyTorch 的环境可继续使用分析所需的 CPU 依赖。具体底层动态库原因仍需原生调用栈定位。

安装包名为 `scikit-image`，对应的 Python 导入名为 `skimage`。使用当前环境的 `python -m pip`，安装位置与运行脚本的解释器一致。训练日志中可选分析库的版本缺失会记录为 `null`。

测试可在 Python 3.8.20、PyTorch 2.4.1、torchvision 0.19.1 配套环境或 Python 3.12 环境运行。覆盖独立进程导入顺序、已有统计补图、主干的前向和反向、检查点读取，以及分组划分和串行任务恢复。服务器上的 CUDA 推理可通过上述 `--device cuda:0` 自检命令验证。

`argparse.BooleanOptionalAction` 和 `Path.is_relative_to` 从 Python 3.9 开始提供。脚本使用兼容 Python 3.8 的参数及路径处理方式，带类型注解的模块启用延迟求值。

测试覆盖合成数据检查、模型前向计算及反向梯度检查，使用随机权重和优化器步骤拦截验证实现。`requirements-dev.txt` 包含运行依赖和 pytest。保存训练时的 `environment.json` 与软件版本，便于复现实验。

## 准备数据索引

以下命令使用项目中的 `dataset/AHU-2025/Processed Data`。在当前服务器项目目录 `/mnt/nas/yizheng/ljj/EI` 下执行即可。若数据保存在其他位置，使用 `--data-root` 指定实际路径。

```bash
python prepare_data.py
```

生成 `artifacts/ahu_manifest.json`，包含有效帧相对路径、全部标签、分类目标、固定划分、类别数量及排除记录。

`noise_files.txt` 保存的是作者的旧绝对路径，程序会统一分隔符，通过最后两级路径匹配。数据准备不修改原图片或噪声列表，也不重新进行 DBSCAN。默认实际解码检查图片，损坏帧及清理后为空的样本会记录并排除。

实际数据中存在 `1061_Tumor,Tumor` 这样的重复标签命名。索引保留原标签并单独记录，分类目标仍按官方规则取第一个标签。

本地已核对的数据目录共有 1,833 个文件夹、125,896 张 JPG。按噪声列表排除 26,097 帧后，预计剩余 1,621 个样本和 99,799 帧，212 个样本没有剩余帧。完整解码若另外发现损坏图片，以索引输出为准。若只需快速核对文件索引，可加 `--no-verify-images`，这一选项会在索引审计记录中标明。

索引存在时不会自动覆盖。更换数据或划分可指定新的 `--output artifacts/another_manifest.json`，后续命令通过 `--manifest` 使用它。

Processed Data 只提供帧文件夹，无法可靠识别哪些原始数据来自视频、静态图像组或同一患者。当前划分是样本级划分。单帧及短序列都保留，以掩码处理长度差异。

## 先做帧相似度分析

无需分类检查点，也不使用预训练网络，在服务器执行即可。

```bash
python analyze_redundancy.py data \
  --data-root "dataset/AHU-2025/Processed Data" \
  --output reports/redundancy
```

首次可用少量样本检查数据路径和输出格式。

```bash
python analyze_redundancy.py data \
  --data-root "dataset/AHU-2025/Processed Data" \
  --limit-samples 20 --max-frames 16 \
  --output reports/redundancy_preview
```

默认分析全部有效样本，也可指定 `--split train` 或 `--split val`。默认序列最多均匀抽取 64 帧进行两两 SSIM 计算，同时单独计算模型实际均匀采样的 8 帧。64 帧上限以上的序列统计是抽样估计。每张有效图片都参与样本内精确重复统计，判定依据为解码后的 RGB 像素及尺寸。

SSIM 在 64×64 灰度缩略图上计算，阈值默认 `0.90 0.95 0.98`。这里的覆盖率表示至少存在另一个高相似帧的帧占比，相似帧对比例表示达到阈值的帧对占比。自身比较和填充位置均排除，只有一帧的样本不参与帧对统计。

输出包括以下文件。

- `summary.json` 保存数据范围、阈值、精确重复计数和逐样本分布汇总。
- `per_sample.csv` 保存每个样本的长度、相似覆盖率、相似帧对比例和实际检查帧数。
- `similarity_distributions.png` 比较序列抽样与模型 8 帧输入中的相似程度。
- `similar_pairs.jpg` 与 `example_pairs.json` 提供原尺寸帧示例和路径，便于人工核对。
- `cross_sample_duplicates.json` 记录不同样本之间的精确重复内容及所在划分。程序保留已经确认的固定划分，报告是否存在跨集合精确重复。

### 从已有统计文件补图

已有 `summary.json` 和 `per_sample.csv` 时，可直接生成 `similarity_distributions.png`。

```bash
python -u analyze_redundancy.py plot --input reports/redundancy
```

补图读取保存的阈值与覆盖率，复用原统计文件。单帧样本的空统计值继续排除。也可用 `--output reports/redundancy_replot` 指定图片输出目录。输入文件缺失、损坏或样本数不一致时，命令会显示具体文件和错误。

高 SSIM 只支持“存在高相似帧”这一观察。静态界面和文字也会提高相似度，相似的病灶帧可能有诊断价值，需结合原图示例判断。逐样本汇总按样本等权计算，长视频不会仅因帧对更多而获得更高统计权重。

## 训练两个基线

下面两条命令会真正启动训练，留到服务器执行。

```bash
python train.py --pooling mean \
  --data-root "dataset/AHU-2025/Processed Data" \
  --output runs/mean_seed42

python train.py --pooling attention \
  --data-root "dataset/AHU-2025/Processed Data" \
  --output runs/attention_seed42
```

两者共用固定索引、ResNet-18、224×224 输入和训练设置。训练按 8 个时间段各随机取一帧，按样本 ID、epoch 和 seed 确定随机性。验证按同一分段规则固定取中间帧。不足 8 帧时保留所有不同帧，并以掩码排除补齐位置。补齐位置也不会进入编码器，避免影响 BatchNorm。

### 更新代码后重新启动

服务器更新代码后，先核对仍在运行的旧任务。旧进程使用启动时加载的代码，需结束对应旧任务后重新启动。

```bash
cd /mnt/nas/yizheng/ljj/EI
ps -u "$USER" -o pid,ppid,stat,etime,pcpu,args | grep -E '[t]rain.py|[a]nalyze_redundancy.py'
ls -ld runs/mean_seed42 runs/attention_seed42
```

核对当前 PID 与命令后，可在原终端用 Ctrl+C 结束对应旧任务。若原终端持续无响应，在另一终端对已核对的 PID 执行 `kill -KILL PID`。重新启动前，已有实验结果的目录需使用新的输出目录，已有检查点的实验可通过 `--resume` 恢复。

在两个终端分别启动平均池化与注意力基线。

```bash
python -u train.py --pooling mean --device cuda:0 --output runs/mean_seed42
```

```bash
python -u train.py --pooling attention --device cuda:1 --output runs/attention_seed42
```

启动日志依次显示模块导入、配置与索引读取、预训练权重初始化、设备初始化和训练开始，每个阶段立即刷新并显示耗时。每轮保存结果、绘图及保存检查点时也显示阶段日志。

默认使用 ImageNet-1K 预训练权重及其归一化参数，首次训练可能下载权重。离线服务器可提供官方 torchvision ResNet-18 的完整 state_dict。

```bash
python train.py --pooling mean \
  --data-root "dataset/AHU-2025/Processed Data" \
  --encoder-weights "/server/weights/resnet18-f37072fd.pth" \
  --output runs/mean_seed42
```

`--no-pretrained` 可以显式使用随机初始化。配置文件中默认 epochs 为 50、batch size 为 8、AdamW 学习率及 weight decay 均为 `1e-4`，使用余弦调度。可通过 `--batch-size`、`--epochs`、`--num-workers`、`--device cuda:0` 覆盖。默认不使用类别重加权或额外空间增强，以便集中比较聚合方式。

每个运行目录保存 `config.json`、`manifest.json`、`environment.json`、`history.csv`、`last.pt`、`best.pt`、最新指标及最佳模型的分类结果。检查点保存优化器、调度器、混合精度和随机数状态。恢复时使用最近检查点，保持原总 epoch 数和训练配置。

```bash
python train.py --resume runs/mean_seed42/last.pt
```

数据迁移时恢复命令也可增加 `--data-root`、`--manifest`、`--device`。索引指纹必须匹配。输出目录已有实验内容时，新实验会要求使用其他目录，避免覆盖结果。

## 冗余校正注意力模块

普通注意力的冻结编码器与分阶段微调配置已加入，运行方式、学习率及选模规则见[训练配置对照](docs/training_recipes.md)。

`redundancy_attention` 联合帧特征相似度与共享分类头的预测一致性估计重复度，在注意力分数中加入可学习的对数重复度校正。模块沿用现有编码器与样本级标签，新增 1 个可学习参数。

```bash
python -u train.py --config configs/redundancy_attention.yaml --device cuda:0
```

方法依据、公式、参数、消融与评估入口详见[模块说明](docs/redundancy_attention.md)。

## 八主干串行实验

这一轮只使用 AHU 数据。八个主干共用分组索引、最多 8 帧、224×224 输入、batch size 8 和 seed 42。各组从 ImageNet-1K 权重全量微调 50 轮，按验证 Top-1 选择 `best.pt`，再用 FP32 评估。MobileNetV4-Conv-Medium 和 MambaOut-Tiny 使用 `timm==1.0.11`。

在服务器项目根目录用原始索引和同一索引生成的全量 `reports/redundancy` 报告准备分组索引。

```bash
python prepare_data.py --grouped-from artifacts/ahu_manifest.json \
  --duplicate-report reports/redundancy \
  --output artifacts/ahu_grouped_seed42.json
```

查看队列，再在所选 GPU 上启动。默认队列先跑 ResNet-18 和 EfficientNet-B0 的普通注意力、旧模块和帧组注意力，其余六个主干各跑普通注意力和旧模块，共 18 项。可用 `--stage pilot` 单独跑前六项。

```bash
python -u run_ahu_experiments.py --dry-run
python -u run_ahu_experiments.py --device cuda:0 --output runs/ahu_multibackbone_seed42
```

中断后用相同输出目录加 `--resume`。脚本会跳过完成的项，并从已保存的 `last.pt` 继续未完成的训练。首轮完成后，可用 `--resume --stage extend-v2` 在其余六个主干上追加新版对照。服务器无法在线取得预训练权重时，可用 `--weights-dir` 指向本地权重目录，每个文件使用 `<backbone>.pt`，内容为对应模型移除 ImageNet 分类层之前的完整 `state_dict`。

新版 `group_attention` 按原始注意力顺序对帧分组。候选帧须与组内每一帧都满足外观相似、类别概率相似和首选类别一致，再以组内最高分帧参与组间注意力。分组过程排除填充帧。每个先导主干的自然对照对同一视频使用两组各 8 帧的真实输入，两个采样组使用相同时间分段。

输出目录中的 `status.json`、各 `attempt-*.log` 和 `results.csv` 分别记录队列状态、子进程日志和分类及人工重复帧结果。`summary.json` 指向成对正确转错误率和自然相似帧评估报告。`natural_frame_pairs.json` 保存供不同模型重用的帧索引和 SSIM。

## V3 Maxsoft 与重复度校正

V3 使用逐类最大值前向和按自然帧重复度校正的软反向，支持原 Maxsoft、视觉校正和完整 V3。两种主干、五组方法和三个训练种子的串行入口为 `run_ahu_v3.py`，完整队列 30 项，先导队列 10 项。

```bash
python -u run_ahu_v3.py --dry-run
```

训练、评估、诊断字段和本地测试见 [V3 运行说明](docs/v3.md)。

## 验证已有检查点

```bash
python evaluate.py --checkpoint runs/mean_seed42/best.pt \
  --data-root "dataset/AHU-2025/Processed Data" \
  --output reports/mean_validation
```

默认使用检查点旁边的 `manifest.json` 和确定性验证采样，输出指标、预测概率和混淆矩阵。评估不下载编码器初始权重。

## 检查模型对重复帧的敏感性

训练结束后，在同一命令中比较两个检查点。

```bash
python analyze_redundancy.py predictions \
  --checkpoint runs/mean_seed42/best.pt \
  --checkpoint runs/attention_seed42/best.pt \
  --data-root "dataset/AHU-2025/Processed Data" \
  --output reports/repetition
```

每个样本的原有有效帧全部保留，按固定规则选出其中一帧，分别追加 0、1、2、4、8 个副本。两个模型使用相同输入及复制位置。编码器处于 eval 模式且按帧独立计算，因此重复缓存的帧特征等价于重新输入相同图片，可以节省推理开销。

脚本先进行整体重复全部帧的控制检查，确认掩码和聚合计算正常，再记录单帧重复时的 Top-k、Macro-F1、预测翻转率、概率变化和该帧组的总聚合权重。复制后的总帧数允许超过 8。`per_sample.csv` 会保存原有效帧数，便于分别查看短序列与完整 8 帧输入。

输出 `summary.json`、`prediction_changes.png`，并在每个模型目录保存逐样本结果与原始输入的分类指标。结果按实际数值保留，可能提升、下降或基本不变。重复帧扰动反映模型的敏感性，仍需结合自然样本的相似分布判断研究问题是否成立。

## 本地检查

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

本地检查覆盖正式入口的初始化、合成数据处理和模型前向及反向梯度检查。数据、虚拟环境、检查点和实验报告都已加入 Git 忽略规则。
