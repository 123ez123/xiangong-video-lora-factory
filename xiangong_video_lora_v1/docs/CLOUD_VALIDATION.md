# 48GB 云端验证记录（2026-09-11）

已在仙宫云 RTX 4090 D 48GB 实例完成最小真实训练。实例为 120GB RAM、114GB 系统盘，PyTorch 2.7.1+cu126，Python 3.12.9；使用 JupyterLab root 终端部署。

候选上游 commit：`50e5efbc8c4170b72878e826ddc735f926408c2d`。
[官方示例](https://github.com/modelscope/DiffSynth-Studio/blob/50e5efbc8c4170b72878e826ddc735f926408c2d/examples/qwen_image/model_training/lora/Qwen-Image-2512.sh) 与 [train.py](https://github.com/modelscope/DiffSynth-Studio/blob/50e5efbc8c4170b72878e826ddc735f926408c2d/examples/qwen_image/model_training/train.py) 已逐项阅读。CLI 名称与原 V1 一致，发现数据列应使用 prompt。

参数对照：

| 参数 | 官方例子 | V1 默认 | 最小测试配置 |
|---|---|---|---|
| max_pixels | 1048576 | 1048576 | 262144 |
| dataset_repeat | 50 | 20 | 1 |
| learning_rate | 1e-4 | 1e-4 | 1e-4 |
| num_epochs | 5 | 5 | 1 |
| lora_rank | 32 | 32 | 8 |
| dataset_num_workers | 8 | 0 | 0 |
| lora_base_model / remove_prefix | dit / pipe.dit. | 相同 | 相同 |
| lora_target_modules | 官方 12 项 | 相同 | 相同 |
| use_gradient_checkpointing / find_unused_parameters | 开启 | 相同 | 相同 |
| model_id_with_origin_paths | 2512 transformer + Qwen-Image text_encoder/vae | 相同 | 相同 |
| dataset_base_path / metadata / output_path | 官方示例目录 | Job 独立绝对目录 | Job 独立绝对目录 |

小 rank/分辨率只降低部分开销，不能让默认单阶段加载稳定进入 48GB。目标环境已实际运行 `train.py --help`，两阶段命令均通过参数校验。

首次 48GB 实跑在同时加载 transformer 与 text encoder 时占用 46.82GiB，追加申请 130MiB 失败。trainer 随后切换为同一 commit 官方 `special/split_training/Qwen-Image-LoRA.sh` 的两阶段结构：第一阶段卸载 transformer 并缓存确定性特征，第二阶段卸载 text encoder/vae 后训练 transformer。

两阶段重跑结果：20 张训练图、1 epoch、repeat 1、rank 8、max_pixels 262144。预处理耗时 51.11 秒，采样峰值显存 16,940 MiB、峰值系统 RAM 3.62 GiB；训练耗时 49.7 秒，采样峰值显存 40,528 MiB、峰值系统 RAM 2.53 GiB。训练完成并生成 `epoch-0.safetensors`，大小 112.68 MiB，包含 1,440 个 LoRA 张量。该结果验证了训练启动、48GB 不 OOM、checkpoint 保存和真实 safetensors 结构；采样值可能漏过瞬时峰值。

网页 `/api/jobs/0d46f0b36296/lora` 下载结果与训练产物的 SHA-256 均为 `846d0b37948e0e0230a36c0b44a9db1f7bfe458a4a58753c39138d5f500f9d68`，验证网页返回的是真实权重文件。

目标机流程：

1. 核实 nvidia-smi、驱动、系统 RAM、磁盘空间、Python/PyTorch/CUDA；使用与上游兼容的 Linux 训练环境，不能照抄本地 Python 3.14 锁文件。
2. clone 官方 DiffSynth，checkout 上述 SHA，安装其依赖；保存 pip freeze、git status 和完整安装日志。
3. 核对权重许可/修订后配置 `.env.cloud-smoke.example` 中的变量到目标机环境；本地仍保持 dryrun。
4. 执行 `python scripts/doctor.py` 与 `python scripts/validate_diffsynth.py`。后者实际调用目标环境 `python train.py --help`，检查 commit、修改状态、每个参数名并保存官方示例和帮助。校验失败不能进入训练。
5. 准备 **20–40 张有权使用的训练图**，核对 metadata 的 image/caption/prompt；样本数量必须实际检查。当前合成视频只保留 10 张，不足以作为该阶段训练集。
6. 运行 1 epoch / repeat 1 的最小训练；实时查看 training.log/resources.json。默认 1800 秒硬超时，失败不重试长训练。
7. 检查真实 checkpoint 的 LoRA 键、加载推理、网页 `.safetensors` 下载内容；保存 GPU 型号、每秒采样的整卡 VRAM 峰值、进程树 RSS、系统 RAM 与耗时。每秒采样可能漏掉瞬时峰值，应配合训练器 CUDA allocator 指标。
8. 结果同步到持久化存储并验证校验和，再手动停止实例并确认平台状态；自动停机尚未实现。

当前 trainer 在每次真实训练前再次执行 preflight。resources.json 为采样值，整卡显存含其他进程。最新 checkpoint 仅作默认下载，所有 checkpoint 保留，尚未质量推荐。

验证后新增 `scripts/install_cloud.sh` 与 `scripts/start_cloud.sh`，把此次手工安装步骤固化为可重复执行流程。网页真实训练进度分为环境校验、特征缓存、LoRA 训练和产物校验。发布脚本会排除 `.env`、训练 Job、缓存和本地虚拟环境。

仙宫云官方 API 核查：已确认平台公开的 [XGC API Playground](https://api-playground.xiangongyun.com/) 和 `https://api.xiangongyun.com/open/` 接口。官方文档列出实例部署、开机、状态查询、关机保留 GPU、关机释放 GPU、销毁和镜像保存等能力；`shutdown_release_gpu` 明确说明释放后 GPU 不再计费，已使用系统盘按 ¥0.00003/GB/小时继续计费。后续 `CloudProvider` 可以基于这些正式接口实现，不使用抓包或第三方逆向 SDK。实际接入前仍需取得用户账户的官方 API 凭证，并验证鉴权头、限流、错误码和异步状态轮询。
