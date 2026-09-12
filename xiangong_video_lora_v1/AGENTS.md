# Codex Project Instructions

先读 `README.md`、`docs/V1_SPEC.md`、`docs/CODEX_HANDOFF.md`。

核心目标：把本项目迭代成“仙宫云上的视频一键训练 Qwen-Image LoRA 工厂”。

规则：
- 先测试现有 V1，再改代码；不要未经验证大重构。
- UI 必须简洁、有明确主次；低频能力二级披露。
- 任何声称“自动人物识别/自动最佳 LoRA”之前必须有可复现测试结果。
- 商用优先：新增模型、OCR、inpainting、embedding 依赖前先检查许可证并记录。
- 云 GPU 计费优先：失败必须尽快停止训练；未来接 CloudProvider 时任务结束必须自动关机。
- 每个阶段都写最小测试，并保留真实失败日志。
