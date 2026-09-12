# 第三方模型与源码许可核查 · 2026-09-11

第三阶段已选择 PaddleOCR 作为可选本地文字检测候选，但默认仍使用无权重启发式检测；未下载或捆绑 OCR、inpainting、embedding 或 Caption 权重。

| 项目 | 观测证据 | 当前决策 |
|---|---|---|
| DiffSynth-Studio | 固定候选 SHA 下 LICENSE 为 Apache-2.0；原文保存 artifacts/upstream/LICENSE | 可继续安装验证，分发保留许可与告知义务；GPU 兼容性未通过 |
| Qwen/Qwen-Image-2512 | 官方 HF 模型元数据在修订 25468b98e3276ca6700de15c6628e51b7de54a26 标记 apache-2.0；独立 LICENSE URL 返回 404 | 保留默认模型 ID；权重尚未下载，部署时保存模型卡与完整许可证据 |
| Qwen/Qwen-Image | 修订 75e0b4be04f60ec59a75f475837eced720f823b6 标记 apache-2.0；LICENSE 原文已保存 | 文本编码器/VAE 候选依赖；分发时附许可 |
| PaddleOCR 3.x / PP-OCRv5_server_det | 官方仓库 LICENSE 与 pyproject 均标记 Apache-2.0，官方文档给出本地 `TextDetection` API 和 `dt_polys` / `dt_scores` 输出 | 可选接入本地文字检测；当前不放入基础 requirements，需在隔离环境完成版本与权重下载证据后才能成为生产默认 |
| advimman/LaMa | 官方仓库标记 Apache-2.0；具体权重分发来源尚未固定 | 源码许可可接受；未核验具体权重包前不下载、不设为默认修复器 |
| Qwen/Qwen2.5-VL-7B-Instruct | 官方模型页标记 Apache-2.0；代码后端固定 revision `bfb8829e...`，权重未随项目分发 | 作为本地备用 Caption 后端；仍需真实动画打标验收 |
| DeepSeek V4.1‑Flash API | 2026-09-10 官方公告确认 `deepseek-flash` 原生支持多模态；当前通过官方托管 API 使用，不分发模型权重 | 作为生产 Caption 候选；上线前需复核 API 服务条款、隐私政策、素材上传授权和实际输出质量 |
| DINOv2 / SigLIP | 尚未选定具体型号和版本 | 不默认加入生产依赖，不能仅按模型家族名称判断许可 |
| jwagner/smartcrop.js | 官方仓库声明 MIT；当前仅参考其“候选窗口评分并返回裁切框”的产品与算法思路，未复制或捆绑其源码 | 可作为未来浏览器端自动裁切候选；如直接分发源码，需同时保留 MIT 许可文本 |

来源：

- [DiffSynth 固定版本 LICENSE](https://github.com/modelscope/DiffSynth-Studio/blob/50e5efbc8c4170b72878e826ddc735f926408c2d/LICENSE)
- [Qwen-Image-2512 官方模型元数据](https://huggingface.co/api/models/Qwen/Qwen-Image-2512)
- [Qwen-Image LICENSE](https://huggingface.co/Qwen/Qwen-Image/blob/main/LICENSE)
- [PaddleOCR LICENSE](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)
- [PaddleOCR 3.x 包元数据](https://github.com/PaddlePaddle/PaddleOCR/blob/main/pyproject.toml)
- [PaddleOCR 本地文字检测 API](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_detection.html)
- [LaMa 官方仓库](https://github.com/advimman/lama)
- [smartcrop.js 官方仓库与 MIT 许可](https://github.com/jwagner/smartcrop.js)
- [Qwen2.5-VL-7B-Instruct 官方模型页](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [DeepSeek V4.1‑Flash 官方公告](https://www.deepseek.com/en/news/deepseek-v4-1-flash/)
- [DeepSeek 视觉 API 文档](https://api-docs.deepseek.com/guides/vision/)

Apache-2.0 不包含非商业使用限制，但不能由此声称训练素材、生成输出或全部传递依赖都已经完成商业权利审查。以上是本次实际取得的证据与接入状态。
