# 板端迁移和验收

## 部署分工

主机为 RK3588，协处理器为 RK1828。前者使用 [RKNN-Toolkit2 2.3.2](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2) 的运行接口，后者的视觉模型支持 [RKNN3 1.0.0 和 1.1.0](rk1828.md)，自带的 Qwen 启动脚本使用 [RKNN3 SDK 1.1.0](https://github.com/airockchip/rknn3-toolkit/tree/V1.1.0)。不要把板上带有独立 .weight 的 yolov5s_relu 文件当作 RK3588 的 BDD 检测图，两者平台、类别表和输出布局都可能不同。

复用已下载的 Qwen3.5-4B 多模态文件。模型来自其他发行版本时，先检查图和权重、分词器、embedding、输入尺寸、运行库、代理、板端固件及厂商适配说明。参考 [Qwen3.5 多模态模型导出说明](https://github.com/airockchip/rknn3-model-zoo/tree/main/examples/Qwen3_5_VL) 和 [对应版本的服务参数](https://github.com/airockchip/rknn3-toolkit/blob/V1.1.0/rknn3-runtime/rkllm3-server/README_CN.md)。本项目不下载大语言模型、不写入固件、不管理系统服务。

## 旧流程到端侧的映射

| 原有环节 | 端侧实现 | 需要验证 |
| --- | --- | --- |
| 切窗、原语触发、候选分组、优先级和队列 | integrations/stream_agent/core.py 和 scheduler.py | 转场前后禁止合并，未完成工作保留 |
| 工具标签与事件卡路由 | integrations/open_screening 下的规则，原始卡库和工具选项摘要保留 | 170 张包含业务扩展草案，外部资料条件保留 |
| BDD 检测、World、姿态 | edge/vision.py 与 edge/models.py | 检测尺寸从 960 调为 640，World 固化 69 个提示短语。局部复查共享同一词表。原先的目标质量门槛和人物框内姿态保留 |
| 场景、地表、运动 | CLIP ViT-B/16 多视图、SegFormer-B0、Supervision ByteTrack、OpenCV LK/RANSAC | 原最新实验默认 Mask2Former。需要对比时在另装 PyTorch 与 Transformers 的工作站加 --mask2former 本地目录 |
| 发现 | edge/qwen.py | 单次图片与卡片长度受上下文限制。缩短卡片提示，程序把临时卡号映射回完整事件 ID、版本和内容摘要 |
| 取证 | [核验工具契约](tools.md)、edge/verify.py 和 edge/evidence.py | 每轮最多 6 张图片。支持区间采样和按轨迹取证。超分默认输入长边 128 像素，超过时可按 128 像素块推理 |

触发和核验共用一组本机权重，请求串行进入服务。触发时发送 enable_thinking=false，核验时发送 true。该参数的实际行为以服务版本和模型模板为准。初筛可以与上一窗口的核验并行，同一视觉图推理加锁。应用不要求服务原生生成 OpenAI function calling 格式。

## PC 侧重建视觉模型

以下为 ONNX 与 RK3588 导出步骤。RK1828 直接使用同一批 ONNX 文件，另建转换环境，见 [RK1828 转换和验收](rk1828.md)。

已有配套包时可跳过。导出输入来自原项目的模型目录及已缓存词表。保留原始文件授权，权重不随 Git 源码提交。使用受信任的输入，在 Linux x86_64 运行。

| 文件或目录 | 用途 |
| --- | --- |
| yolo11l-visdrone.pt | 原项目 BDD 十类检测器，须核对 person、rider、car 等实际类别 |
| yolov8s-worldv2.pt、world-text-features.pt | 固定与 config/world-vocabulary.json 同序的嵌入，字典键 embeddings |
| yolo11n-pose.pt | 17 个人体关键点 |
| ViT-B-16.pt | CLIP 图像编码器，文本向量在导出时缓存 |
| segformer-road-b0/ | Cityscapes 的 config.json、pytorch_model.bin |
| RealESRGAN_x4plus.pth | RRDBNet 四倍超分 |

本次导出使用 Python 3.10、torch 2.5.1、ultralytics 8.4.216、transformers 4.28.1、clip-anytorch 2.6.0、onnx 1.17.0、onnxruntime 1.20.1 和原项目的 BasicSR RRDBNet 模块。转换时建议另建环境，按瑞芯微的 2.3.2 依赖要求安装。重新导出时检查输出形状、标签顺序和实际视频结果。config/models.sha256 只对应随包提供的构建，重建后应在独立目录验收并重新生成清单。

```bash
python scripts/export_vision.py /path/to/original-models --out models
# 转换环境
for name in bdd world pose scene segment sr; do
    python scripts/convert_rk3588.py "models/$name.onnx" || exit 1
done
python3 scripts/fetch_sdk.py
sha256sum models/*.{rknn,onnx,json} > config/models.sha256
```

脚本的输入是浮点 RGB。YOLO 分支先等比例补边，输出为已解码的 xywh 和类别概率，NMS 在主机执行。CLIP 特征归一化和提示向量相似度也在主机执行。转换禁用 INT8 量化，后续量化需单独准备真实场景校准集。

## 验收与故障定位

1. 先运行 `python -m pytest -q`。单元测试需要另外安装 pytest，本机模型和板端驱动不参与这些测试。
2. 用 check-models 比较每个 RKNN 输出到 ONNX 的形状、有限值和余弦相似度。该比较是数值冒烟检查。查看实际画面中的检测框、姿态、轨迹和分割结果，逐事件检查是否误排。
3. 用 --screen-only 跑同一视频的两个业务范围。逐窗对照 screening.json 的 selected_card_refs 和 decisions。先用 --conservative 跑对照，再启用视觉排除测漏检。
4. 用 probe 验证本地 VLM 的多图排序、JSON、请求模式。返回了文本也可能没有正确使用视觉输入。出现 HTTP 错误时检查本机端口、服务启动日志、上下文和视觉模型。不要用纯文本结果代替通过。
5. 完整跑短片和长片，抽查每个 jobs 目录的 result.json、task.json、tools.json 和 evidence-index.json。核验分组中事件 ID 和多个源窗口可能重叠，不能直接当作实际事件计数。
6. 记录稳态处理时长、每窗积压、内存峰值、温度和模型异常率。按相同标注分别测初筛漏排、触发召回、最终准确性和证据不足占比。只有持续跟上 10 秒步长且积压稳定，才有依据评估实时能力。

## 本次工作站验证

以已有长视频开头 12 秒、19 fps 为例，使用 ONNX CPU 路径和原规则。公安候选从原实验的 69 变为 70，多保留未戴头盔。城管从 95 变为 90，多保留围挡设置不规范，少保留道板破损及 5 项垃圾设施和环境事件。该比较没有使用人工真值。不同模型和抽样参数会改变保留集合，需重点核查新增排除。

另用真实视频、真实六个视觉模型和脚本化的本机 HTTP 回复，跑通初筛、触发分批、一次模拟线索、五项取证、证据回指和队列恢复。核验测试结果为证据不足，不代表任何真实事件结论。未在实板验证 NPU、代理、Qwen 视觉理解、性能或生产可用性。
