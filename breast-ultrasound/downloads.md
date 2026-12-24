# 乳腺超声视频数据下载

服务器数据根目录为 `/mnt/nas/yizheng/ljj/EI/dataset/`。两套数据各用自己的状态和断点文件记录进度。

**2026-12-24 14:14（UTC+8）接续流程核查。** 两套数据此前均因连接中断退出，当前已由 `breast-ultrasound/prepare_and_train.py` 继续下载。WHBUS 为 64.57%，MICCAI-BUV 为 18.16%，两份 `.part` 文件持续增长。当前控制器 PID 为 `707127`，部署代码为 `9605612`，每套数据使用两个并发请求、每段 256 KiB。完成后分别执行完整性校验、解压、全量帧与视频输入检查，通过后按现有 R3D-18 默认配置依次在 GPU 0 训练。7-Zip 便携工具已放入项目运行目录，Kinetics-400 权重缓存也在提前准备。最新启动记录位于服务器 `breast-ultrasound/artifacts/prepare_and_train/launcher.json`，每套数据的阶段状态和训练日志位于同目录的 `<dataset>/status.json`、`<dataset>/training.log`。此前下文中的单独下载 PID 保留为历史记录，当前任务以这个接续目录为准。

**2026-12-24 08:56（UTC+8）恢复核查。** 反向代理恢复后，两套下载已在服务器通过 `127.0.0.1:1080` 并行续传。WHBUS 从 1,395,621,290 字节继续，PID 为 `667965`；MICCAI-BUV 从 181,341,989 字节继续，PID 为 `667966`。核查时进度分别为 63.24% 和 4.34%，两者在 12 秒内均新增 1 MiB，下载锁及进程均正常。当前两项启动记录分别位于服务器 `artifacts/whbus_download_runtime/launcher.json`、`artifacts/miccai_buv_download_runtime/launcher.json`，`pid_scope` 均为 `server`，`transport` 均为 `server_proxy`。本机反向代理辅助进程为 `artifacts/ahu_reverse_proxy.py`，本地 `7890` 代理和反向通道持续运行时，服务器下载可以继续。

## MICCAI-BUV（当前并行下载）

本地旧脚本为 `artifacts/download_miccai_buv.py`，只下载 MICCAI 2022 BUV 的 7z 压缩包，目标目录是 `dataset/MICCAI-BUV/`。现已将可部署版本保存为项目根目录的 `download_miccai_buv.py`，支持断点续传、互斥锁和等待上游数据校验完成后再启动。官方文件 `Miccai 2022 BUV Dataset.7z` 为 4,206,824,798 字节。

2026-12-23 23:38 核对时，WHBUS 已下载约 49.5%，MICCAI-BUV 尚未启动。最初配置为等待 WHBUS 完成；用户明确要求并行后，23:56 已移除等待条件。服务器可直接访问官方文件时，可运行以下独立命令：

```bash
http_proxy=http://127.0.0.1:1080 https_proxy=http://127.0.0.1:1080 \
  /mnt/nas/yizheng/ljj/env/mvi/bin/python -u download_miccai_buv.py \
  --output /mnt/nas/yizheng/ljj/EI/dataset/MICCAI-BUV
```

旧等待进程 `630468` 已停止。独立服务器进程 `632251` 通过反代建立新 TLS 连接时失败并退出，本机访问同一官方文件正常。因此当前使用本机工作区中的运行辅助脚本并行流式传入服务器：

```powershell
python -u artifacts/relay_miccai_buv.py
```

该辅助脚本位于本地忽略目录，复用已保存的 SSH 连接与主机密钥；源文件仍来自同一官方链接。2026-12-24 00:05 已在本机后台启动 PID `24432`，00:08 压缩包已实际写入约 10.5 MB（0.25%），7z 起始头校验通过。同期 WHBUS 为 54.54% 且仍在下载，证明两个任务已实际并行传输。文件只完整保存在服务器，没有 `--after-status` 条件。

本机启动记录为 `artifacts/miccai_buv_download_runtime/relay_launcher.json`，含日志路径。服务器 `artifacts/miccai_buv_download_runtime/launcher.json` 标明 `mode: parallel`、`transport: ssh_relay`、`pid_scope: local`，其中 PID 属于本机，不能当作服务器进程号。状态仍为 `dataset/MICCAI-BUV/download_status.json`。检查实际文件增长、本机控制器和已有文件锁后再决定是否重启。标准脚本保留等待参数供其他运行方式使用，当前任务未启用。

下载后校验文件大小与 7z 首尾头 CRC。若服务器有 `7z`、`7zz` 或 `7za`，进一步运行完整压缩包测试；否则状态中的 `verification: size_and_7z_headers` 只表示头部校验，不代表已做完整数据 CRC 测试。原始压缩包不会自动解压。

MICCAI-BUV 的发布入口为 [CVA-Net 官方仓库](https://github.com/jhl-Det/CVA-Net)。后续用于分类时需要处理作者 README 中的重复视频和标签勘误。

## WHBUS

来源为论文 *Using Segment-Level Attention to Guide Breast Ultrasound Video Classification* 的 [SAG-Net 官方仓库](https://github.com/imzhangyd/SAG-Net)及其[公开数据文件夹](https://drive.google.com/drive/folders/13oBWsRzKooeZBD6eRMHs6Mpf7ZeiPQHo)。新增脚本 `download_whbus.py` 使用 Python 3.8 及以上的标准库，下载以下三个原始文件：

| 文件 | 字节数 |
| --- | ---: |
| `buvimgs.zip` | 2,210,177,000 |
| `tsm_train.txt` | 10,499 |
| `tsm_val.txt` | 2,647 |

默认保存至 `/mnt/nas/yizheng/ljj/EI/dataset/WHBUS/`。脚本支持 `.part` 断点续传、单任务锁、即时进度、HTTP 字节范围校验、官方清单语法检查和完整 ZIP CRC 校验。下载完成不自动解压，原始清单内容保持不变，训练前另行处理清单内的原作者路径。

在可以访问 Google Drive 的服务器上运行：

```bash
python -u download_whbus.py
```

### 通过反向代理在服务器下载（当前方式）

2026-12-23 21:34（UTC+8）已验证用户开启的反向转发可用：服务器的 `127.0.0.1:1080` 连接本机 HTTP 代理 `127.0.0.1:7890`，WHBUS 与 MICCAI-BUV 的官方压缩包均通过 32 字节范围和签名检查。反向转发命令在本机运行：

```powershell
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R 1080:127.0.0.1:7890 -p 10073 yizheng@5.tcp.cpolar.cn
```

服务器下载进程只需设置自身的代理环境变量，无需更改训练环境或全局配置：

```bash
http_proxy=http://127.0.0.1:1080 https_proxy=http://127.0.0.1:1080 \
  /mnt/nas/yizheng/ljj/env/mvi/bin/python -u download_whbus.py
```

21:37 已停止本机原 WHBUS 中转进程，改由服务器后台进程从已有的 268,730,377 字节继续下载。21:39 核对时已增长到 282,361,865 字节（12.78%），进程和日志均正常。当前服务器启动记录为 `artifacts/whbus_download_runtime/launcher.json`，其中包含 PID、日志路径、代理和续传起点；进度仍写入 `dataset/WHBUS/download_status.json`。脚本中的 `transport: direct` 表示直接写服务器文件，代理路由由启动记录的 `transport: server_proxy` 标明。先检查现有进程与状态，再决定是否手动运行上述命令。

23:45 手工反向通道中断后，WHBUS 曾重试失败退出，已保留约 1.12 GB 的 `.part` 文件。23:48 使用本机后台辅助进程 `artifacts/ahu_reverse_proxy.py` 恢复了同一回环转发，记录在本机 `artifacts/ahu_proxy_runtime/launcher.json` 和 `state.json`；23:49 服务器从断点恢复 WHBUS，当前 PID 为 `631122`。23:51 核对时 WHBUS 为 51.09%，MICCAI-BUV 仍在等待。当前先核查已有通道，再决定是否需要手工重建 SSH 转发。

服务器进程后台运行期间，**本机需要保持开机联网、本地 `7890` 代理和有效反向转发运行**。当前辅助进程在后台维护转发；采用手工方式时保留 `ssh -N` 会话。断开时保留 `.part` 文件，恢复代理后可续传。

### 本机 SSH 流式中转（备用方式）

最初服务器直连 Google Drive 超时、本机访问成功时，使用以下方式从本项目的 Windows 工作目录直接流式传至服务器，文件不在本地完整落盘：

```powershell
python -u download_whbus.py --via-ssh
```

`--via-ssh` 依赖本地的 Paramiko 和已保存的 `artifacts/ahu_remote.py`、连接信息、主机密钥，沿用当前服务器入口。中转进程运行期间，本机需要保持联网。它先传输两个小清单，再传输压缩包；ZIP 校验在服务器执行，不占用 GPU。重复运行同一命令可接续已有部分文件，已完成的原始文件会先检查大小并在最终阶段做完整校验。

只探测运行该命令的机器能否下载，或重新校验已有文件：

```bash
python download_whbus.py --probe
python download_whbus.py --verify-only
```

进度写入目标目录的 `download_status.json`，只有三个文件通过验证才记录 `completed`，其中 `extracted: false` 表示尚未解压。训练接入前先核对标签、患者分组和类别分布，再适配分类与重复帧评估。
