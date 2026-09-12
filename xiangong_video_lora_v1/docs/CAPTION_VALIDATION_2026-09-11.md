# DeepSeek V4.1‑Flash Caption 验证 · 2026-09-11

## 结论

官方 `deepseek-flash` 视觉 API 已真实连通。3 张由本项目视频抽帧流程生成并裁切为 1024×1024 的合成测试图全部返回英文 Caption，并通过长度、空内容和元描述质量门槛。总耗时 14.85 秒。

本次只证明 API 格式、图片理解、错误门槛和输出写入能力；测试图为彩色几何图形，不足以证明动画角色、复杂背景和镜头语言的 Caption 质量。生产默认仍需使用真实动画帧与人工评分表做盲测。

## 发现并修复的问题

初始提示同时列出过多禁止项，V4.1‑Flash 在 `max_tokens=512` 时把全部 completion token 用于 reasoning，返回空正文并以 `finish_reason=length` 结束。平台正确拒绝空 Caption，没有继续训练。

修复方式：把提示改为简短、正向的画面描述要求，保留后置质量检查。合成图片重新请求后正常得到正文。真实动画测试再次发现 512 token 会被 reasoning 耗尽，因此上限提高到 2048；同一图片的异常短答或空正文最多重试三次。

## 已验证行为

- 模型请求名：`deepseek-flash`。
- 图片通过 JPEG Base64 data URL 发送，`detail=original`。
- API Key 只从 `.env` 的 `DEEPSEEK_API_KEY` 读取，不写入报告、Caption 缓存或发布 ZIP。
- 连续三次网络/API 失败会终止任务。
- 空正文、异常英文词数以及 `this image`、`subtitle`、`watermark` 等元描述会被拒绝。
- 真实动画长视频测试会把字幕、演职员表、标题卡、醒目标志和社交界面隔离，不进入训练目录。
- Caption 缓存键包含图片 SHA-256、训练模式、模型版本标识和提示版本。
- Caption 自动质量评分会提示景别、构图、光线、色彩、材质、动作、环境缺项，并检测同批次高度相似描述；编辑后重新计算并写入证据。
- Caption 审核接口与桌面/390px 手机页面已完成浏览器验证，质量分和检查原因可见，人工确认前不会进入训练。

机器可读结果保存在 `artifacts/caption-api-validation.json`。
