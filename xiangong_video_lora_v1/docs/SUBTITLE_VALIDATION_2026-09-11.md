# 字幕检测阶段验证 · 2026-09-11

## 结论

已接入可选的本地 PaddleOCR 3.x 文字检测适配器。默认仍使用轻量启发式检测；只有显式设置 `SUBTITLE_DETECTOR_BACKEND=paddleocr` 才加载模型。当前完成检测、候选替换依据、mask、修复器接口、修复质量门槛和证据保存；尚未接入经过许可与画质验收的 LaMa 权重。

## 实际环境

- Windows 10，Python 3.12.14 隔离环境
- `paddlepaddle==3.2.1`
- `paddleocr==3.5.0`
- 模型：`PP-OCRv5_server_det`
- 设备：CPU
- 下载源：Paddle 官方 BOS 地址

官方模型落盘文件：

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| inference.json | 402480 | af5876933d8806a1b50d895867e0781e135cd92ff37381992828fc8d1b842d28 |
| inference.pdiparams | 87932887 | 183146fe9d9910352f68482f623bcbbb9fa7b9e8fa1463b9ad288cef00524d2d |
| inference.yml | 903 | 28fb721efc3634fc8aa677e474b9602cb815a91cf569ef357a7a553d7b3ce685 |

## 实测

合成 960×540 中英字幕图：底部字幕被检出并生成膨胀 mask，顶部标题因不在字幕带而被排除。字幕风险 0.7867；首次运行含模型加载 37.609 秒。

现有 FFmpeg 测试视频同一镜头的三个候选点：

| 时间点 | 预期 | PaddleOCR 风险 | mask |
|---|---|---:|---|
| 0.75 秒 | 有字幕 | 1.0 | 有 |
| 1.50 秒 | 无字幕 | 0.0 | 无 |
| 2.25 秒 | 有字幕 | 1.0 | 有 |

模型已缓存时，三个候选总检测耗时 1.297 秒，系统正确选择 1.50 秒的无字幕帧。测试证据位于 `artifacts/subtitle-validation/`，发布 ZIP 不携带模型权重。

另生成了一个 3 秒、三个候选始终带字幕的镜头。系统确认三个候选风险均为 0.7867，只对评分最高的候选尝试一次修复。OpenCV Telea 开发基线让 OCR 风险降为 0，且 mask 外 MAE 为 0，但清晰度由 478.32 降至 77.92，低于质量门槛，最终记录 `repair_failed / repair_too_blurry` 并保留原始审核证据。修复失败或缺少修复器的硬字幕帧会从训练数据集剔除。

开发中发现并修复一处写图判断 Bug：`numpy.tofile()` 成功时返回 `None`，旧判断会误报写入失败；现改为检查 `cv2.imencode()` 的布尔结果后再写文件，并增加回归测试。

## 许可与限制

PaddleOCR 官方仓库和 3.5.0 包元数据标记 Apache-2.0，官方文档提供 `TextDetection` 本地推理接口。下载的模型目录本身没有单独 LICENSE 文件，因此目前记录官方来源和哈希，但不把该记录扩展成对全部数据、权重与商用场景的法律保证。

- [PaddleOCR LICENSE](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)
- [PaddleOCR 3.x 包元数据](https://github.com/PaddlePaddle/PaddleOCR/blob/main/pyproject.toml)
- [官方 TextDetection 文档](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_detection.html)

下一步必须用真实动画素材覆盖描边字、彩色字、竖排字、片头文字、UI 文字和字幕遮脸等误检场景，然后才可把 PaddleOCR 设置为默认。只有重要镜头的全部候选均有字幕时才进入修复；当前已实现修复失败剔除，人工审核 UI 尚未完成。
