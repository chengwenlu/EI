# 乳腺超声视频数据下载

服务器数据根目录为 `/mnt/nas/yizheng/ljj/EI/dataset/`。数据获取和模型适配分别进行，当前下载不会修改 AHU 训练任务。

## 已有 MICCAI-BUV 脚本

本地旧脚本为 `artifacts/download_miccai_buv.py`，只下载 MICCAI 2022 BUV 的 7z 压缩包，目标目录是 `dataset/MICCAI-BUV/`。脚本位于本地忽略目录；存在脚本不代表服务器已下载数据。2026-12-23 20:53（UTC+8）检查时，服务器上尚不存在 MICCAI-BUV 和 WHBUS 两个目录。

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

服务器进程后台运行期间，**本机需要保持联网、本地代理开启，并保留 `ssh -N` 反向转发会话**。断开时保留 `.part` 文件，恢复代理后可续传。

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

进度写入目标目录的 `download_status.json`，只有三个文件通过验证才记录 `completed`，其中 `extracted: false` 表示尚未解压。当前获取 WHBUS 不代表已经用它训练或已决定替换 AHU，后续应先核对标签、患者分组和类别分布，再适配分类与重复帧评估。
