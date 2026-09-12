# V1 实际验证记录 · 2026-09-11

## 结论与范围

本地 V1 的上传 → 切镜 → 多候选选帧 → 质量分析 → 去重 → metadata → dry-run → 页面进度 → 下载已实测通过。
这次验证不代表真实 Qwen LoRA 训练、动画角色识别或商业生产验收通过。
第二阶段缺少可访问的仙宫云 48GB 实例，未启动计费实例、未下载底模权重、未执行真实训练。

用户追加暗色要求后，界面已统一改为暗色，桌面/手机截图与浏览器报告重新生成。

## 实际环境

- Windows，Python 3.14.5，独立 `.venv`；安装了 `requirements.txt`。
- 本机 NVIDIA GeForce RTX 4070，12282 MiB；不能冒充云端 48GB 验证环境。
- FFmpeg/ffprobe 已在 PATH。FFmpeg N-125365-g9a01c1cb6a。
- 完整本地依赖快照：`requirements-lock-windows-py314.txt`。该快照含浏览器测试依赖，不能作为 Linux GPU 环境锁文件。
- Chromium 版本见 `artifacts/browser-report.json`；1280×900 与 390×844，zh-CN，Asia/Shanghai。

## 基线与修复

原始 `pytest -q`：2 passed。原始 `python scripts/doctor.py`：ModuleNotFoundError。
原始真实 HTTP dry-run 成功，但下载 ZIP 只有 DRY_RUN.json。
新增回归用例先得到 6 failed / 3 passed，保存在 `artifacts/regressions-before.txt`。

| 问题 | 根因与修复 | 验证 |
|---|---|---|
| doctor 直接执行失败 | scripts 为导入起点，补项目根路径；ASCII 状态标记兼容 Windows 终端；缺必需项时非零退出 | 子进程与直接命令 |
| 中文图片路径打不开 | OpenCV imread 的 Windows 路径支持限制，改用 NumPy 读字节＋imdecode | 中文文件名回归 |
| 空数据集显示成功 | 缺有效帧门槛，整理阶段拒绝空数据集 | 空集回归 |
| 下载缺训练集 | 原来仅打包 final；现在包括 training、metadata、配置、选帧和日志 | HTTP ZIP 解包逐行核对路径 |
| metadata 无法搬到云端 | 绝对路径改为 training/ 相对路径 | ZIP 内路径逐一存在 |
| caption 与 DiffSynth 不兼容 | 当前上游读取 prompt；保留 caption，同时新增相同内容的 prompt 列 | 源码对照＋CSV 回归 |
| 无权重也报真实训练成功 | 原 trainer 返回目录；现在检查 safetensors 格式与 LoRA key，保留所有 epoch，最新文件为默认下载 | 合成 tensor 文件测试；不是实训 |
| 未完成任务能下空包 | 下载限定终态，真实 LoRA 限 completed | API 409 回归 |
| 多次下载争用同一 ZIP | 每次生成独立临时 ZIP，响应结束后删除 | 实际浏览器/API 下载 |
| 状态读写和任务重启 | 原子替换 JSON＋读写锁；启动时把未完成任务标记中断 | 重启状态回归 |
| 多任务争用 GPU | 同一应用进程内串行执行，必须单 worker 部署 | 代码约束；尚无跨进程队列 |
| 上传空文件、超限残留 | 早期拒绝并删除已写文件 | 400/413 回归 |
| 字幕候选仅加权排序 | 先在清晰候选中优先低风险帧，再排序；保存每个候选的时间和质量 | 选帧回归 |
| UI 终态仍继续轮询 | setInterval 在首次终态后重建；改为非重叠 setTimeout，终态返回 | 浏览器终态请求计数 |
| 页面刷新丢任务／失败显示完成 | 存储当前 Job ID，失败与 dry-run 独立展示 | 浏览器刷新及损坏 MP4 |
| 无法键盘选择上传／模式 | 文件输入和 radio 不再 display:none；增加焦点样式 | 键盘聚焦与页面检查 |
| OpenCV 重复安装 | scenedetect 新版依赖 GUI OpenCV 且旧 extra 无效，固定到已验证 0.6 系列，只装 headless | pip check |
| 云端 accelerate 可能来自镜像全局环境 | 命令改为当前 `sys.executable -m accelerate.commands.launch`，确保 DiffSynth 与训练器使用同一虚拟环境 | 命令构造回归＋云端重新 preflight |

## 可复现的端到端输入与结果

`scripts/make_test_video.py` 用固定种子生成几何画面，通过 FFmpeg 编码为 36 秒、640×360、12fps MP4：12 个硬切镜头、重复镜头、运动主体、间歇字幕。无真实商业视频参与本次验证。

`scripts/smoke_test.py` 通过真实 Uvicorn HTTP 服务执行三个模式，逐行核对 ZIP 内 metadata、图片、Caption/prompt 和配置，并确认没有伪造 safetensors：

| 模式 | 状态 | 镜头 | 候选帧 | 训练帧 | 去重 | 字幕风险 |
|---|---|---:|---:|---:|---:|---:|
| AUTO | dryrun_done | 12 | 36 | 10 | 2 | 5 |
| STYLE | dryrun_done | 12 | 36 | 10 | 2 | 5 |
| CHARACTER | review_required | 12 | 36 | 10 | 2 | 5 |

检测方法确认为 AdaptiveDetector，非静默退化；见结果 ZIP 内 scenes.json。
初次修复后 AUTO/STYLE 预处理用时 3.71/3.55 秒；最终重跑时间以 `artifacts/*-job.json` 为准。
字幕已修复数量为 **0**，当前风险检测是启发式，合成场景亮色边缘会误报。不得将“风险 5”称为“修复 5”。
人物数据集只是审核候选，未做人物裁剪、身份筛选或可靠聚类；AUTO_APPROVE_CHARACTER 不再绕过门槛。

实际启动命令：`uvicorn app.main:app --host 0.0.0.0 --port 7860`。
测试命令（先激活 .venv）：

```text
pytest -q
python scripts/doctor.py
python scripts/make_test_video.py
python scripts/smoke_test.py
python scripts/browser_smoke.py
python -m pip check
```

最终单元/回归测试：17 passed，2 条第三方 Starlette/httpx/AnyIO 弃用警告，未忽略。
doctor：FFmpeg、ffprobe 通过，dryrun 必需项通过；accelerate 与 DiffSynth 缺失如实报告。
pip check：No broken requirements found。
浏览器实测：桌面和手机上传、进度、刷新恢复、数据集下载、终态停止轮询、无横向溢出、损坏视频失败展示均通过；无 pageerror。
截图和原始结果：`artifacts/`。浏览器初版测试脚本在导航后读取旧响应，修正为导航前读取；这是测试脚本错误，不是应用故障。

## 云端状态与不可混淆的测试

`scripts/validate_diffsynth.py` 在本机实际执行后按预期失败：目标 DiffSynth 未安装。见 `artifacts/cloud-preflight-local.txt` 与 `artifacts/cloud-preflight/preflight.json`。
上游 SHA、官方示例和 train.py 已获取并保存于 `artifacts/upstream/`，只是源码审计证据，**未标为经过 GPU 验证的 commit**。
子进程失败/超时终止以真实本地 Python 进程测试；checkpoint 接口用小型合成 safetensors 测试。
这些不证明 Qwen 训练开始、无 OOM、保存真实 LoRA、模型可加载推理或生成质量达标。
真实 GPU 型号、峰值 VRAM、RAM 和训练时长：待云端实跑，当前没有可报告数值。

## 后续阶段状态

2. 48GB 云训练：外部访问阻塞；校验和资源记录工具已准备。
3. OCR/mask/inpainting：未引入模型。现有字幕启发式需要可靠检测替换。
4. 动画人物检测/裁剪/跨镜头聚类：未实现；必须建立带身份标签、跨角度的动画基准。
5. Qwen-VL Caption：未实现；现阶段仍是保守模板 Caption。
6. 固定 Prompt 出图、checkpoint 指标与推荐：未实现；不得把最新 epoch 称作最佳。
7. 云生命周期：官方稳定 API 尚未确认，未接非公开接口，也未实现自动关机。

当前单进程本地队列不具备跨进程锁、持久化调度或断点续训。服务被强制杀死时的训练子进程/GPU 计费兜底仍需云端独立 watchdog；训练超时只终止进程，不代表云实例停机。公开部署前还需要访问控制与上传入口限流。以上均保留为生产验收项。
