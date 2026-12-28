# 核验工具和初筛能力

在项目根目录执行 `.venv/bin/python -m edge.tool_catalog` 可以离线查看五个工具的定义、调用示例、视觉组件和全部 99 项初筛标签。该命令只依赖已安装的 Python 环境，不会加载模型或启动服务。

## 五个核验工具

| 板端定义 | 何时使用 | 结果与限制 |
| --- | --- | --- |
| [detect_objects](../config/tools/detect_objects.json) | 定位行人、骑手或车辆，按需选择类别、帧率和置信度 | 批次号、类别、置信度、目标框和预览。漏检不能证明目标不存在 |
| [track_objects](../config/tools/track_objects.json) | 判断跨帧运动、停留或准备跟随裁剪 | 在同一检测批次内返回轨迹号、首末秒、帧数及最大框面积。轨迹可能断开 |
| [crop_region](../config/tools/crop_region.json) | 先看原始像素，必要时扩大边缘保留地面等上下文 | 支持原图帧号、固定区域和跟随轨迹。固定区域不会跟随目标移动 |
| [enhance_contrast](../config/tools/enhance_contrast.json) | 低对比度或背光时复查整帧、固定框或已跟踪的目标 | 返回 CLAHE 结果和处理前后的亮度、对比度与边缘数。也会放大噪声 |
| [super_resolve](../config/tools/super_resolve.json) | 普通裁剪仍看不清时对照原图 | RealESRGAN 四倍重建。可能产生虚假细节，确定结论还需非超分证据 |

每个文件同时定义 `description`、使用条件、结果、限制、带参数说明的 `inputSchema`、只读标记和可执行示例。[加载器](../edge/tool_catalog.py)会检查名称、必需说明、输入结构及示例。文件缺失或示例无效会阻止启动。修改定义时请同步更新版本和回归测试。工具标识、版本、内容摘要和代码摘要随任务保存，旧任务不会在定义变化后混用新结果。

核验时，[verify.py](../edge/verify.py) 从进程内的 `tools/list` 读取定义。它将五个工具的用途、前置条件、返回内容、限制、参数说明和示例写入每轮 Qwen 请求。模型一次返回一个 JSON 指令，[evidence.py](../edge/evidence.py) 通过 `tools/call` 校验并执行。触发阶段只找候选事件。板端不用模型服务原生的函数调用接口，也不开放网络工具端口。

## 在当前核验窗口取证

以下三轮示例先定位车辆，再关联轨迹，最后跟随裁剪。第三轮的 `track_id` 必须来自第二轮的实际结果。允许跳过工具直接结束，也可只用已知坐标裁剪。

```json
{"tool":"detect_objects","arguments":{"classes":["car"],"detection_id":"D1","fps":4,"conf":0.3}}
```

```json
{"tool":"track_objects","arguments":{"detection_id":"D1"}}
```

```json
{"tool":"crop_region","arguments":{"mode":"track","detection_id":"D1","track_id":1,"expand":1.5,"max_frames":3}}
```

- `start` 和 `end` 一起给出，单位为窗口内的秒，含起点、不含终点。范围必须落在当前窗口和所引用的检测批次内。省略时使用整个有效区间。单帧可用 `frame` 或 `time`，两者互斥。
- `bbox` 为原帧归一化的左上角和右下角坐标，四个数都在 0 到 1 之间。`mode` 可为 `bbox`、`track`、`full`。跟随目标先执行跟踪，使用对应批次与轨迹号。跟踪模式按实际检测帧移动，不能同时指定固定框、`time` 或另设采样率。
- 同一核验任务可保留多个检测批次，省略批次号时跟踪最近的检测。不能覆盖已有批次、引用其他任务或读取其他视频。
- 每次工具调用可按定义生成最多 24 张预览，Qwen 每轮最多接收 6 张。超分按轨迹选取时最多处理面积最大的两帧并附原图。最终结论只能引用模型实际见过的图片。

## 原系统存档与板端差异

| 文件 | 内容 |
| --- | --- |
| [harness_contracts.json](../config/tools/upstream/harness_contracts.json) | 逐字节保留原始工具名、英文描述、参数结构、默认值及工作站超时配置 |
| [harness_descriptions.json](../config/tools/upstream/harness_descriptions.json) | 原系统五份独立描述及来源摘要 |
| [runtime_catalog.json](../config/tools/upstream/runtime_catalog.json) | 从原系统的 `catalog()` 和 `_adapter_catalog()` 导出的模型接口和内部适配接口，含运行时追加的裁剪时间参数 |
| [vision_tools.json](../config/vision_tools.json) | 六个视觉模型和跟踪、相机补偿、对比度增强的输入输出、用途与实现位置 |
| [tool_capabilities.json](../integrations/stream_agent/tool_capabilities.json) | 19 项场景、55 项目标、25 项行为的原始定义、绑定与未命中处理规则 |

存档里的工作站路径只记录来源。五个板端定义覆盖原模型接口全部参数名。运行时按照板端资源和视频访问边界执行下列约束。

| 项目 | 板端行为 |
| --- | --- |
| 视频和窗口 | `video` 只能省略或填 `current`。应用从已登记任务取得视频，最长 22 秒。原适配器的窗口、检测、跟踪内部引用由当前任务和批次管理 |
| 检测 | 保留上一版板端空参数调用。默认检测全部十类，阈值 0.12，约每秒 4 帧并补充原始关键帧，默认最多 6 张标注图。可显式选择原工作站的骑手类别、8 帧/秒和 0.3 阈值 |
| 轨迹与区域 | 单批次可省略 `detection_id`，也可显式指定。增加 `frame` 选择原图，`mode` 可从框或轨迹推断。跟随轨迹需要已有跟踪结果 |
| 超分与设备 | 输入长边默认上限 128 像素，可调至 1280。大于模型输入时按重叠瓦片推理。`device` 可填 auto、cpu、rknn，其中 rknn 对应 RK3588 或 RK1828，回执的 backend 字段区分两种芯片。需换后端时在运行前选 `--cpu sr` 或 `--backend`，不接受 CUDA |
| 调用预算 | 保留板端每个任务最多六次取证的限制。原工作站的子进程超时值保存在存档中。板端进程内执行工具，Qwen 请求另设超时 |
| 初筛 | 保留 170 张事件卡引用的注册表及摘要。导出的 `tool_binding` 为旧版描述，`binding` 为板端解析结果。默认使用 SegFormer-B0 与固定词表 YOLO-World。尚无算法覆盖的标签仍按原规则处理 |

## 复核一次运行

- `<输出目录>/tool-catalog.json` 保存本次工具和初筛能力映射。`plan.json` 保存版本与摘要。
- `jobs/<任务号>/tool-catalog.json` 保存核验工具快照。`round-*.json` 记录每轮提示词、图片和模型回复。
- `tools.json` 在调用成功后记录实参、工具版本、返回图片和实际展示编号。`detect_objects-*.json`、`track_objects-*.json` 保存该批次逐帧结果。跨帧检测次数不能直接作为人数。
- `evidence-index.json` 记录原视频帧号、原视频秒数、窗口相对秒数和图片摘要。`result.json` 保存最终引用。

工作站安装测试依赖 pytest 后可执行 `python -m pytest -q`。部署包解压并安装后，可用 `.venv/bin/python scripts/run_regression.py VideoEventAgent-demo-52s.mp4 --backend rknn --out runs/regression` 跑前 12 秒的流程回归。该脚本使用模拟 Qwen 回复，同时检查五条调用回执。实际模型选择工具的效果需要用正常的 `edge run` 验证。
