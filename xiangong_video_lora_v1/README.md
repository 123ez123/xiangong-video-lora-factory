# 仙宫云 Video → LoRA Factory V1

面向商用动画生产的第一版可运行骨架：上传一个视频，自动完成候选帧提取、基础质量筛选、字幕风险判断、数据集整理，并生成 Qwen-Image-2512 LoRA 训练任务。默认 `dry-run`。真实训练已在仙宫云 RTX 4090 D 48GB 环境完成最小验收。

## 2026-09-11 实际开发状态

已保留原架构完成本地 V1 验证及修复：67 项测试通过；doctor 的 dryrun 必需项通过；36 秒 FFmpeg 测试视频经真实 HTTP 上传，得到 12 镜头、36 候选、10 训练帧；桌面/手机浏览器验证视频/多图上传、裁切审核、Caption 审核、进度、刷新恢复和结果下载通过。

详情：[阶段实测记录](docs/VALIDATION_2026-09-11.md)、[云端验证记录](docs/CLOUD_VALIDATION.md)、[字幕检测实测](docs/SUBTITLE_VALIDATION_2026-09-11.md)、[许可核查](docs/LICENSE_REVIEW.md)。原始日志、ZIP、截图在 `artifacts/`。

仙宫云最小实测使用 20 张图、1 epoch、rank 8：两阶段采样峰值显存分别为 16,940 MiB 和 40,528 MiB，生成 112.68 MiB、含 1,440 个 LoRA 张量的真实权重；网页下载文件与原文件 SHA-256 一致。第三至七阶段尚未完成，不以占位代码声明完成。

## V1 已实现

- 极简 Web 页面：上传一个视频，或直接上传一组图片 → 选 AUTO / 风格 / 人物 → 裁切审核 → Caption 审核 → 开始训练。图片输入会跳过镜头分析与抽帧，并保留所选图片进入裁切。
- FastAPI 后端与本地任务状态持久化。
- 视频切镜：优先 PySceneDetect AdaptiveDetector；不可用时自动退化为均匀采样。
- 长视频镜头识别会按已处理时间实时更新进度，例如 `已分析 05:20 / 28:41`，避免完整解码期间页面停在固定百分比。
- 每镜头 25% / 50% / 75% 三点候选取帧，自动选择清晰度更高、字幕风险更低的一帧。
- 入选帧按训练宽高比做内容感知构图裁切；默认输出 1024×1024，并在 `crops.json` 保存每张图的原尺寸、裁切框和输出尺寸。
- 裁切审核支持移除废图与撤销移除；只有确认审核后才从训练集剔除，并同步更新 metadata、裁切证据和训练帧数量。
- 基础去重、模糊评分、字幕风险检测；可选 PaddleOCR 3.x 文字框适配器会生成字幕 mask 并保留检测证据。
- 风格数据集自动整理与 metadata.csv 生成。
- Caption 自动质量评分会检查景别、构图、光线、色彩、材质、动作和环境信息，并标记过短、内容缺项及批次内高度相似的描述，供审核页优先检查。审核页同时显示英文训练词和中文释义；可编辑中文后批量同步回英文，并在此阶段自定义最终 trigger token。
- 视觉模型会把字幕、演职员表、标题卡、醒目标志和社交界面返回为文字重画面并从训练集隔离；偶发短答会自动重试三次。
- 人物模式保留接口与审核状态；V1 不伪装“全自动角色识别已完成”。
- Qwen-Image-2512 DiffSynth LoRA 命令生成器。
- `dry-run` / `diffsynth` 两种训练后端。
- 结果、日志、配置、训练集按 Job 隔离。
- 已接入仙宫云官方 Open API 的已有实例开机、状态轮询和关机释放 GPU，并通过 SSH 密钥上传数据、执行训练和取回 LoRA；首次云端安装与 API/SSH 凭证仍需人工配置。

## V1 明确未完成（交给 Codex 接着做）

1. 动画人物自动检测 + 跨镜头角色聚类（建议 DINOv2/SigLIP + 人物检测/分割，而不是仅靠人脸模型）。
2. 经许可和真实动画画质验收的硬字幕修复模型；PaddleOCR 检测/mask、修复器接口、质量门槛和失败剔除已完成，LaMa 权重尚未固定。
3. DeepSeek V4.1‑Flash 视觉 API 已完成代码接入、缓存和输出质量门槛；真实 API 已通过 3 张合成测试图，尚缺真实动画帧盲测，默认仍使用模板避免把未验收素材测试冒充生产验收。
4. 自动 checkpoint 评测、风格一致性评分、人物污染评分、最佳 epoch 推荐。
5. 仙宫云真实账户联调：当前已有实例的开机、训练、取回结果和自动释放 GPU 已用模拟 API/SSH 通过测试；自动创建/销毁新实例暂未启用。
6. 真正队列化任务系统（Redis + RQ/Celery/Arq）与断点续训。
7. 云存储/对象存储归档和训练完成自动释放 GPU。

## 页面设计原则

默认暗色界面，使用深石墨背景、浅色主按钮和清晰的键盘焦点。主界面只保留三个核心动作：

1. 拖入视频
2. 选择训练模式
3. 开始训练

训练参数、GPU、Rank、LR、字幕策略等全部放到“高级设置”里，默认折叠。任务开始后，页面主视觉从上传区切换成「当前进度 + 关键数据 + 推荐结果」，不堆按钮、不堆解释文字。

## 快速启动

需要 Python 3.10+、FFmpeg。

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
```

浏览器打开：`http://127.0.0.1:7860`

Windows 使用 `.venv\Scripts\python.exe` 和 `.venv\Scripts\uvicorn.exe`。已测试的本地依赖固定在 `requirements-lock-windows-py314.txt`，仅适用于该本地验证环境。
训练服务必须使用单 worker，真实训练时关闭 `--reload`；同进程 Job 串行运行，重启后未完成任务会标记中断，不自动恢复训练。

## 重现本地验证

```bash
pytest -q
python scripts/doctor.py
python scripts/make_test_video.py
# 另一个终端保持 uvicorn app.main:app --host 0.0.0.0 --port 7860 运行
python scripts/smoke_test.py
pip install playwright
playwright install chromium
python scripts/browser_smoke.py
```

AUTO 当前走风格预处理；CHARACTER 始终停在审核候选集，旧 AUTO_APPROVE_CHARACTER 参数不会放行未经角色识别的人物训练。
完成页的“下载标准数据集”会导出连续编号的 `images/*.jpg`、同名 Caption `.txt`、DiffSynth 使用的 `metadata.csv`、Hugging Face ImageFolder 使用的 `metadata.jsonl`、`dataset_manifest.json` 和说明文件。“更多 → 下载完整审计记录”另行包含裁切源图、配置、选帧/裁切/Caption 证据、日志和状态。生产 Caption 可设置为 DeepSeek V4.1‑Flash 视觉 API；没有 API Key 的本地开发默认使用模板，模板 Caption 仅用于流程测试，不可作为正式训练数据。

启用 DeepSeek 视觉打标时，将 `.env.deepseek.example` 中的设置复制到 `.env`，填入 `DEEPSEEK_API_KEY`。图片以 Base64 内联方式直接发送至官方 API，不需要公开图片 URL；模型返回结果通过英文词数、元描述禁用词和 trigger 校验后才写入 `metadata.csv`。缓存记录可避免同一图片重复计费。Caption 生成后页面逐张显示图片、质量分、检查原因、英文训练词和持久化的中文释义；中文修改需点击“同步中文修改到英文”，确认后才开始训练。触发词也在这一审核阶段填写，并统一写入最终 Caption。质量分用于排序人工检查，不作为训练质量的最终结论。无人值守任务可设置 `CAPTION_REVIEW_REQUIRED=false`。

固定比例裁切发生在选帧之后、Caption 和训练之前。`CROP_WIDTH` / `CROP_HEIGHT` 控制最终训练图片尺寸；当前默认 1024×1024，与 `MAX_PIXELS=1048576` 对齐。算法只根据边缘细节和色彩重心建议构图，不做人脸或人物专用紧裁。审核界面参考 BIRME：先显示自动建议，允许逐张拖动、滚轮或滑杆缩放和恢复自动，确认后才继续训练。`CROP_REVIEW_REQUIRED=false` 可用于无人值守任务跳过人工确认。

直接上传图片支持 JPG、JPEG、PNG、WEBP 和 BMP。风格/AUTO 模式最多 120 张，人物模式最多 80 张；同一任务不能混合视频和图片。系统会保留原始文件名映射作为审计记录，内部使用安全的连续文件名，再进入与视频相同的裁切、双语打标、数据集打包和训练流程。

可选 PaddleOCR 检测已完成隔离环境实测。安装 `requirements-ocr.txt` 并设置 `SUBTITLE_DETECTOR_BACKEND=paddleocr` 后，会对每个候选帧执行本地文字检测、生成字幕 mask，并继续遵循“同镜头优先换成无字幕帧”的策略。真实动画素材精度和 LaMa 修复尚未验收，因此生产默认仍为 `heuristic`。

## 真实训练（仙宫云 GPU）

V1 默认：

```env
TRAINER_BACKEND=dryrun
```

部署并验证 DiffSynth-Studio 后改为：

```env
TRAINER_BACKEND=diffsynth
DIFFSYNTH_ROOT=/workspace/DiffSynth-Studio
BASE_MODEL_ID=Qwen/Qwen-Image-2512
```

复制 `.env.cloud-smoke.example` 中的配置到目标机环境，安装固定 commit 后先执行 `python scripts/validate_diffsynth.py`。该脚本实际运行目标环境的 `train.py --help`，校验两个阶段的参数并保存报告；每次真实训练也会执行此门槛。commit `50e5efbc8c4170b72878e826ddc735f926408c2d` 已通过 48GB GPU 最小实测。

训练数据 metadata.csv 格式为（当前 DiffSynth 读取 prompt；caption 同时保留用于追溯）：

```csv
image,caption,prompt
training/frame_0001.jpg,"my_style, animated frame","my_style, animated frame"
```

> 注意：第一次在仙宫云真实训练前，让 Codex 对照当前 DiffSynth-Studio 仓库实际 `train.py` 参数再跑一遍 `--help`，禁止盲跑旧参数。

真实训练必须生成可解析且包含 LoRA 键的 `.safetensors` 才能标记完成。网页可直接下载最新 checkpoint，全部 checkpoint 放在“更多”的完整包内；最新不代表最佳，自动质量评测尚未接入。资源采样存 resources.json，训练失败存 training.log/failure.log。默认 30 分钟训练进程超时；这不会自动停止云实例计费。

### 已部署实例的一键安装与启动

将发布 ZIP 解压到仙宫云后，在项目目录运行：

```bash
bash scripts/install_cloud.sh
bash scripts/start_cloud.sh
```

安装脚本会复用系统 PyTorch，创建项目虚拟环境，安装应用依赖，将 DiffSynth-Studio 固定到已验证 commit，并实际执行 doctor、两阶段 `train.py --help` 校验和测试。已有 `.env` 会保留，不会被覆盖。启动脚本再次执行环境门槛，以单 worker、无 reload 方式启动 7860 端口。

当前网页可自动执行视频预处理、数据审核和标准数据集导出。配置 `.env.xiangong.example` 后，合格数据集会显示“开始仙宫云训练（会产生费用）”：用户确认后自动开机、SSH 上传、运行两阶段 DiffSynth 训练、下载并校验 LoRA，最后关机释放 GPU。流程当前使用已有实例，自动创建/销毁新实例尚未启用，详见 `docs/CLOUD_AUTOMATION.md`。

## 目录

```text
app/
  main.py                 FastAPI 入口
  config.py               全局配置
  jobs.py                 Job 状态存储
  pipeline/
    video.py              切镜/抽帧
    quality.py            清晰度/字幕风险/去重
    dataset.py            数据集与 metadata.csv
    orchestrator.py       总任务流
  trainers/
    base.py               训练器接口
    diffsynth.py          Qwen-Image-2512 训练器
    dryrun.py             无 GPU 演示训练器
  static/
    index.html            极简 UI
    app.js
    styles.css
scripts/
  doctor.py               环境自检
  run_dev.sh
docs/
  V1_SPEC.md              产品/技术规格
  CODEX_HANDOFF.md        给 Codex 的继续开发清单
```

## 商用注意

- 本项目自身代码可按你后续需要设置许可证；当前不附带第三方模型权重。
- Qwen-Image 模型、DiffSynth-Studio、OCR、修复模型等第三方组件的许可证在正式商用前必须由 Codex 再次核对当前版本。
- V1 明确不引入 ProPainter 等已知非商业权重作为默认依赖。
