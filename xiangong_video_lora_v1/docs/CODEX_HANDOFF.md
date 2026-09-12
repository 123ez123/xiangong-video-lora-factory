# Codex 接手开发清单

## 2026-09-11 接手进展

先阅读 [实际验证报告](VALIDATION_2026-09-11.md) 和 [云端准备](CLOUD_VALIDATION.md)，避免重复宣称基线功能已完成。
本地第一阶段已实际验证并修复，17 项回归通过，桌面/手机浏览器通过。原架构保持。
当前阻塞为缺少可访问的仙宫云 48GB 实例；未执行真实 LoRA 训练。
候选 DiffSynth commit 已记录，脚本会在目标环境运行 --help；不能把本地合成 safetensors 单测当作真实训练产物。
下一步在目标机安装后做 20–40 张最小训练、记录实际资源与产物，再按下述第三至七优先级推进。

## 第一优先级：先跑通 V1

- 阅读 README、V1_SPEC 和代码。
- 不重写架构，先运行 `python scripts/doctor.py`。
- 本地用 dry-run 跑一个 30~90 秒 MP4，确保：上传 → 切镜 → 三点候选帧 → 质量筛选 → metadata.csv → DRY_RUN.json 全链路成功。
- 修复所有异常后再上仙宫云。

## 第二优先级：仙宫云真实 Qwen-Image-2512 LoRA

- 在 48GB GPU 实例安装/固定 DiffSynth-Studio commit。
- 对照当前官方 `examples/qwen_image/model_training/lora/Qwen-Image-2512.sh` 与 `train.py --help`，校验 V1 的 DiffSynth trainer 参数。
- 修改 `.env`: `TRAINER_BACKEND=diffsynth`。
- 用 20~40 张数据做最小训练验证，确认最终 `.safetensors` 实际输出位置，并让 API 返回可下载文件。
- 记录峰值 VRAM、RAM、训练时间、失败原因。

## 第三优先级：字幕

- 先做检测/替换，不要一上来整视频 inpaint。
- 每个镜头扩大到 5 个候选采样点；只要存在低字幕风险帧就不修。
- 接 PaddleOCR/DBNet 生成文字 mask。
- 仅对最终入选帧做 LaMa 等静帧修复。
- 任何第三方模型/权重上线前复核商用许可。

## 第四优先级：动画角色聚类

禁止仅用普通真人 face recognition。

建议流程：人物/主体检测 → 裁剪/分割 → DINOv2 或 SigLIP embedding → DBSCAN/HDBSCAN → 跨镜头聚类 → 自动生成角色封面 → 用户只需在必要时纠错。

验收：同一角色换角度/表情能聚在一起；不同角色相似发型/服装不应大量串组。

## 第五优先级：Caption

接 Qwen-VL 本地 Captioner，支持批量与缓存。

- style：弱化特定人物身份，强化画面/材质/色彩/镜头描述。
- character：固定 trigger，强化角度/表情/身体可见范围。
- Caption 结果可追溯并写入 metadata.csv。

## 第六优先级：自动评测

每个 epoch/checkpoint 自动生成固定测试组。先保存全部结果，再计算：

- Style similarity
- Prompt adherence
- Character leakage
- Generalization

UI 只突出“推荐 LoRA”，其他 checkpoint 放“更多”里。

## 第七优先级：仙宫云全自动生命周期

先确认官方稳定 API/Token 文档，再实现 `CloudProvider`。必须支持：创建实例、启动、就绪、提交训练、结果持久化、训练结束自动关机。若只有非公开逆向 API，不作为生产默认实现。

## UI 硬要求

- 不允许把训练参数平铺在首页。
- 首页只有：视频、训练类型、开始训练。
- 高级设置默认折叠。
- 任务开始后，最突出：当前阶段、百分比、推荐结果。
- 低频日志、checkpoint、caption 编辑、GPU 细节都二级披露。
- 手机端也要可用。
- 不增加没有明确价值的按钮、Tab、说明文字。
