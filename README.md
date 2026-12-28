# VideoEventAgent

在 HZ-RK3588_RK182X 主板上运行视频事件初筛、触发、取证与核验。输入为本地视频文件。应用仅向本机 127.0.0.1 发送多模态请求，无需云端 API Key。当前提供板端候选版本，真机加载和性能验收待完成。

| 环节 | 运行位置 | 内容 |
| --- | --- | --- |
| 视频切窗 | RK3588 CPU | 12 秒观察窗，10 秒步长。相邻未启动同场景任务最多合并一次，上限 22 秒 |
| 初筛 | RK1828 或 RK3588 NPU，配合主机 CPU | BDD YOLO、固定词表 YOLO-World、YOLO11n-pose、CLIP、SegFormer-B0、ByteTrack、相机运动补偿、事件卡规则 |
| 触发 | RK1828 | Qwen3.5-4B 同时读图片和候选卡，按批次关闭思考，保留语义线索及可见原语 |
| 核验 | RK1828 和 RK3588 | 同一 Qwen 请求开启思考，自主选择检测、跟踪、裁剪、对比度增强、RealESRGAN 超分 |
| 留证 | RK3588 磁盘 | 事件引用、时间窗、工具回执、图片摘要、结论及不确定性 |

内含公安 73 张、城管 97 张事件卡。卡库覆盖范围与已通过实测的事件数量应分别统计。涉及身份、布控、业务权限、长时间观察等条件的事件仍需外部证据，结论只供复核。

[核验工具定义和调用示例](docs/tools.md) · [五份板端 JSON](config/tools/) · [原系统工具存档](config/tools/upstream/) · [视觉模型和初筛组件](config/vision_tools.json)

安装后执行 `.venv/bin/python -m edge.tool_catalog` 可查看五个核验工具的参数、描述和用法，以及 99 项初筛标签的实际绑定。每轮核验从同一份定义生成 Qwen 提示词，并按对应的输入结构检查调用。

## RK1828 视觉工具

[下载 v0.1.0-rc.3 板端包和拼接测试视频](https://github.com/ZycC811/VideoEventAgent/releases/tag/v0.1.0-rc.3) · [增量安装、模型分配及板测步骤](docs/rk1828.md)

六个视觉模型均有 RK1828 版本。系统固件、代理和运行库为 1.0.0 时，完成下方安装后先独立验证视觉工具。无需启动 Qwen。

```bash
.venv/bin/python -m edge check-models --backend rk1828 --out runs/check-1828
.venv/bin/python -m edge run --backend rk1828 --screen-only --video ../VideoEventAgent-demo-52s.mp4 --domain 公安 --seconds 12 --out runs/screen-1828
```

`--backend rk1828` 默认选择 SDK 1.0.0。加 `--rk3588 bdd pose` 可将行人车辆检测和姿态分给 RK3588。省略 `--backend` 沿用原来的 RK3588 视觉路径。两套 RK1828 模型已在转换期模拟器上核对，实板验收待完成。

## 1. 准备板端文件

推荐将配套的 VideoEventAgent-board.tar.gz 和同名 .sha256 校验文件复制到板端，在空目录执行以下命令。包内已包含源码、两套各 6 组 RK1828 图与权重、6 组 RK3588 图和 ONNX 对照模型、ARM64 Python 3.10 离线依赖、项目内的瑞芯微用户态文件。Qwen 文件使用板端已下载的版本。

```bash
sha256sum -c VideoEventAgent-board.tar.gz.sha256
tar -xzf VideoEventAgent-board.tar.gz
cd VideoEventAgent
bash scripts/board_status.sh
bash scripts/setup_board.sh
.venv/bin/python -m edge check-models --out runs/check
```

Git 源码中包含规则、170 张卡和转换脚本。大文件单独分发。只克隆源码时，从配套包提取 models、wheels、vendor 三个目录到项目根目录再运行上述脚本。没有配套包时参见 [模型导出与验证](docs/migration.md)。

主机目标为 Ubuntu 22.04 aarch64、Python 3.10、G++、FFmpeg、librknnrt 2.3.2。Python 仅负责编排和部分视觉后处理，RK3588 和 RK1828 视觉模型由 C++ 分别调用 librknnrt 和 librknn3_api，Qwen 使用原生 rkllm3-server。板端无需 PyTorch、Transformers 和 RKNN3 Python 包。安装脚本只写项目目录。如缺少 venv、libGL 或 GLib，可在主机按需安装 python3.10-venv、libgl1、libglib2.0-0。

自检会在六个模型上运行固定输入并与本机 ONNX 输出做数值比较。输出见 runs/check/checks.json。低相似度或张量形状错误需排查，不能据此推断某个事件不存在。单个 NPU 图有问题时，可在命令末尾加 `--cpu world scene` 显式指定这些模型走 CPU，或加 `--backend onnx` 全部走 CPU。模型有错误时程序不会静默跳过。

## 2. 先单独验证初筛

```bash
VIDEO=/path/to/test.mp4
.venv/bin/python -m edge run --video "$VIDEO" --domain 公安 --seconds 12 --screen-only --out runs/screen-police
.venv/bin/python -m edge run --video "$VIDEO" --domain 城管 --seconds 12 --screen-only --out runs/screen-urban
```

将 VIDEO 换为本机视频。上述两条默认命令只用 RK3588。检查 runs/screen-police/windows/*/screening.json 中逐卡去留和排除原因。默认沿用已有视觉排除规则。端侧分辨率和分割模型变化可能引起漏排或误排，标定前可加 `--conservative`，此时只按业务范围排除，视觉工具照常运行。

## 3. 启动本地 Qwen

**先处理版本差异。** 已知板端有系统 1.0.0 代理和运行库、独立 1.2.0 库，而 Qwen 模型的参考验证版本为 1.1.0。本项目自带的 Qwen 启动脚本固定使用 [RKNN3 V1.1.0 的服务和库](https://github.com/airockchip/rknn3-toolkit/blob/V1.1.0/rknn3-runtime/rkllm3-server/README_CN.md)。请在固件、代理和 API 均已匹配 1.1.0 的环境使用自带 Qwen 服务。当前系统 1.0.0 先执行独立视觉自检，不能仅替换动态库。脚本不会停止系统服务、覆盖 /usr/lib、切换驱动或刷写固件。

1. 用 `bash scripts/board_status.sh` 和 `systemctl status <实际代理PID>` 确认代理由哪个服务管理，记录原服务名和恢复方式。共享设备上先结束相关任务。在维护窗口内按设备厂商流程切换代理，确认固件支持。禁止同时运行两个代理。
2. 需要临时使用包内 1.1.0 代理时，在原代理正常退出后，在终端 A 用下面的命令前台运行。若 BSP 需要额外参数，按厂商配置指定。启动失败或 rknn-smi 看不到协处理器时，停止测试并恢复原服务。
3. 终端 B 运行启动脚本。它检查 6 个模型文件、项目库、唯一运行的代理二进制，并仅为当前进程设置库路径。如果代理由 root 运行导致无权读取进程文件，使用 `CHECK_ROOT_PROXY=1 bash scripts/start_qwen.sh`，该选项只对 cmp 检查使用 sudo。

```bash
# 终端 A，确认系统代理已停止后才执行
python3 scripts/fetch_sdk.py --offline
LD_LIBRARY_PATH="$PWD/vendor" "$PWD/vendor/rknn3_transfer_proxy"

# 终端 B
bash scripts/start_qwen.sh

# 终端 C
.venv/bin/python -m edge probe --out runs/probe
```

脚本默认从 `/home/hzhy/models/Qwen3.5-4B/Qwen3.5-4B-384x384-w4a16-8-28672` 加载，支持 QWEN_DIR 覆盖。文件前缀为 Qwen3.5-4B-llm 和 Qwen3.5-4B-vision。语言模型需要 .rknn、.weight、.tokenizer.gguf、.embed.bin，视觉模型需要 .rknn 和 .weight。服务使用 384×384、单会话、8192 上下文，可用 CTX_SIZE 调整。端口为 8080，修改 PORT 后给客户端传同一 `--port`。

探针发送两张和六张不同顺序的色块，检查两种思考参数下的多图输入和 JSON 回复。探针失败先看 runs/probe 的响应。它不证明服务真的启用了推理模式，也不评价事件识别精度。已有兼容的同机 Qwen 服务可直接执行探针。测试结束后退出服务和临时代理，按记录恢复原代理，检查 rknn-smi。

## 4. 完整运行

```bash
.venv/bin/python -m edge run --video "$VIDEO" --domain 公安 --seconds 12 --out runs/first
.venv/bin/python -m edge run --video "$VIDEO" --domain 城管 --seconds 12 --out runs/urban
```

先看 summary.json、queue.json 和 jobs/*/result.json，再去掉 `--seconds 12` 运行全片，换一个新输出目录。支持可定位的恒定帧率视频，长片可用 `--no-merge` 关闭合并并跳过 FFmpeg 转场预扫。当前为离线回放，不能以任务入队速度代替实时性能。

- 端侧默认每窗取 6 张关键帧、每批 8 张卡。可用 `--dense-trigger` 恢复约每秒 2 帧，`--batch-size` 可设 1 至 30，超过上下文时减小批次。所有保留卡都进入触发，无 Top-K 丢弃。
- 输出状态为 evidence_supported_candidate、not_supported、needs_review。error 和未完成批次单独记录，不归入无异常。相同命令可继续已中断的队列，已保存的错误任务也会保留。重测错误项、改配置或换模型后使用新目录。
- 核验端向 Qwen 提供受限 JSON 工具协议，由进程内的 tools/list 和 tools/call 分派，最多 6 次工具调用。保留原始帧和回执，模型只能引用实际返回过的证据。默认不开放网络工具服务。
- 仅执行五工具集成回归可运行 `.venv/bin/python scripts/run_regression.py "$VIDEO" --backend rknn --out runs/regression`。这里使用模拟 Qwen 回复，输出不得用作业务判定。

[迁移差异、原始模型清单、验证范围与排查](docs/migration.md)
