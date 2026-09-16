from __future__ import annotations

import json
import re
import shlex
import shutil
import time
from pathlib import Path, PurePosixPath
from typing import Callable

from safetensors import safe_open

from app.cloud.ssh import SSHExecutor
from app.cloud.xiangong import XiangongClient
from app.config import settings
from app.trainers.base import TrainRequest, TrainResult, Trainer
from scripts.build_release import build as build_release


class XiangongCloudTrainer(Trainer):
    """Run the validated DiffSynth trainer on one existing Xiangongyun instance."""

    def __init__(self, client_factory: Callable[[], XiangongClient] | None = None,
                 executor_factory: Callable[..., SSHExecutor] = SSHExecutor,
                 release_builder: Callable[[Path], None] = build_release) -> None:
        self.client_factory = client_factory or self._client
        self.executor_factory = executor_factory
        self.release_builder = release_builder

    @staticmethod
    def _client() -> XiangongClient:
        return XiangongClient(settings.xiangong_api_token.get_secret_value(), settings.xiangong_api_url)

    @staticmethod
    def validate_configuration() -> tuple[str, Path, str]:
        instance_id = settings.xiangong_instance_id.strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{4,80}', instance_id):
            raise ValueError('请先配置有效的 XIANGONG_INSTANCE_ID')
        key = settings.xiangong_ssh_key_path.expanduser()
        if not str(key) or not key.is_file():
            raise ValueError('请先配置可用的 XIANGONG_SSH_KEY_PATH；不会使用明文密码自动登录')
        project = settings.xiangong_project_root.rstrip('/')
        pure = PurePosixPath(project)
        if not pure.is_absolute() or '..' in pure.parts or not re.fullmatch(r'/[A-Za-z0-9._/-]+', project):
            raise ValueError('XIANGONG_PROJECT_ROOT 必须是安全的绝对路径')
        if not settings.xiangong_api_token.get_secret_value().strip():
            raise ValueError('请先配置 XIANGONG_API_TOKEN')
        return instance_id, key, project

    @staticmethod
    def _validate_weights(final_dir: Path) -> Path:
        weights = sorted(final_dir.rglob('*.safetensors'), key=lambda path: path.as_posix())
        if not weights:
            raise RuntimeError('云端训练完成但未下载到 LoRA safetensors')
        for path in weights:
            with safe_open(str(path), framework='numpy') as handle:
                keys = list(handle.keys())
            if keys and any('lora' in key.lower() for key in keys):
                return path.resolve()
        raise RuntimeError('云端产物不包含有效 LoRA 张量')

    def train(self, req: TrainRequest) -> TrainResult:
        instance_id, key, project = self.validate_configuration()
        lifecycle_path = req.job_dir / 'cloud-lifecycle.json'
        events: list[dict] = []

        def event(name: str, **details) -> None:
            events.append({'event': name, 'timestamp': time.time(), **details})
            lifecycle_path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding='utf8')

        client = self.client_factory()
        training_error: BaseException | None = None
        gpu_may_be_allocated = False
        try:
            instance = client.get_instance(instance_id)
            event('instance_checked', status=instance.get('status'), price_per_hour=instance.get('price_per_hour'))
            gpu_may_be_allocated = instance.get('status') == 'running'
            executor = self.executor_factory(
                instance.get('ssh_domain', ''), int(instance.get('ssh_port') or 22),
                instance.get('ssh_user') or 'root', key,
            )
            if instance.get('status') != 'running':
                if req.progress:
                    req.progress('启动云 GPU', 76, '正在启动仙宫云实例')
                client.boot(instance_id)
                gpu_may_be_allocated = True
                event('boot_requested')
                instance = client.wait_for_status(
                    instance_id, {'running'}, settings.cloud_ready_timeout_seconds,
                    progress=lambda value: req.progress('启动云 GPU', 76, f"实例状态：{value.get('status')}") if req.progress else None,
                )
            event('instance_running')

            ssh_deadline = time.monotonic() + min(settings.cloud_ready_timeout_seconds, 180)
            while True:
                try:
                    executor.run('true', timeout=30)
                    break
                except RuntimeError:
                    if time.monotonic() >= ssh_deadline:
                        raise TimeoutError('实例已运行，但 SSH 在 3 分钟内仍未就绪')
                    if req.progress:
                        req.progress('等待 SSH', 77, 'GPU 已启动，正在等待 SSH 服务')
                    time.sleep(3)
            event('ssh_ready')

            remote_dir = f"{project}/data/remote-jobs/{req.job_dir.name}"
            release = req.job_dir / 'cloud-release.zip'
            if req.progress:
                req.progress('同步训练程序', 78, '正在同步训练脚本与云端配置')
            self.release_builder(release)
            executor.upload([release], '/tmp', timeout=settings.training_timeout_seconds)
            remote_release = f'/tmp/{release.name}'
            executor.run(
                f"mkdir -p {shlex.quote(project)} {shlex.quote(remote_dir)} && "
                f"unzip -oq {shlex.quote(remote_release)} -d {shlex.quote(project)} && "
                f"rm -f {shlex.quote(remote_release)}",
                timeout=settings.training_timeout_seconds,
            )
            release.unlink(missing_ok=True)
            event('code_synced')
            if req.progress:
                req.progress('准备云环境', 79, '正在检查云端 Python 环境与依赖')
            executor.run(
                f"test -x {shlex.quote(project + '/.venv/bin/python')} || "
                f"(cd {shlex.quote(project)} && bash scripts/install_cloud.sh)",
                timeout=settings.training_timeout_seconds,
            )
            if req.progress:
                req.progress('上传训练数据', 80, '正在通过 SSH 上传训练图片与 Caption')
            executor.upload([req.job_dir / 'training', req.metadata_csv], remote_dir,
                            timeout=settings.training_timeout_seconds)
            event('dataset_uploaded', remote_dir=remote_dir)

            command = (
                f"cd {shlex.quote(project)} && "
                "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && "
                f".venv/bin/python scripts/train_dataset.py --dataset-dir {shlex.quote(remote_dir)} "
                f"--output-name {shlex.quote(req.output_name)} --trigger {shlex.quote(req.trigger)} "
                f"> {shlex.quote(remote_dir + '/cloud-training.log')} 2>&1"
            )
            if req.progress:
                req.progress('云端训练 LoRA', 82, '特征缓存与 LoRA 训练正在仙宫云执行')

            best_loss: float | None = None
            remote_log = remote_dir + '/cloud-training.log'

            def training_heartbeat(elapsed: float) -> None:
                nonlocal best_loss
                minutes, seconds = divmod(int(elapsed), 60)
                metric = ''
                try:
                    tail = executor.run(f"tail -c 12000 {shlex.quote(remote_log)} 2>/dev/null || true", timeout=20).stdout
                    losses = [float(value) for value in re.findall(
                        r'(?:train[_ ]?loss|loss)[\s=:"\']+([0-9]+(?:\.[0-9]+)?)', tail, re.IGNORECASE
                    )]
                    if losses:
                        current = losses[-1]
                        best_loss = min([best_loss] + losses) if best_loss is not None else min(losses)
                        metric = f' · 当前 loss {current:.4f} · 最佳 {best_loss:.4f}'
                except RuntimeError:
                    pass
                progress = 82 + min(12, int(elapsed / max(settings.training_timeout_seconds, 1) * 12))
                if req.progress:
                    req.progress('云端训练 LoRA', progress, f'已运行 {minutes:02d}:{seconds:02d}{metric}')

            executor.run_with_heartbeat(
                command, timeout=settings.training_timeout_seconds,
                heartbeat=training_heartbeat, interval=10,
            )
            event('training_finished')

            if req.progress:
                req.progress('下载训练结果', 96, '训练完成，正在下载并校验 LoRA 文件')
            if (req.job_dir / 'final').exists():
                shutil.rmtree(req.job_dir / 'final')
            executor.download(f'{remote_dir}/final', req.job_dir, timeout=settings.training_timeout_seconds)
            try:
                executor.download(f'{remote_dir}/cloud-training.log', req.job_dir,
                                  timeout=settings.training_timeout_seconds)
            except RuntimeError:
                pass
            output = self._validate_weights(req.job_dir / 'final')
            event('result_downloaded', output=output.name)
            return TrainResult(output_path=output, command=['ssh', instance_id, 'scripts/train_dataset.py'], backend='xiangong')
        except BaseException as exc:
            training_error = exc
            event('training_failed', error=str(exc))
            raise
        finally:
            if settings.cloud_auto_release_gpu and gpu_may_be_allocated:
                try:
                    if req.progress and training_error is None:
                        req.progress('释放云 GPU', 99, '正在关机并释放 GPU，停止计费')
                    client.shutdown_release_gpu(instance_id)
                    event('release_gpu_requested')
                    client.wait_for_status(instance_id, {'shutdown', 'destroyed'}, settings.cloud_ready_timeout_seconds)
                    event('gpu_released')
                except BaseException as release_error:
                    event('gpu_release_failed', error=str(release_error))
                    if training_error is None:
                        raise RuntimeError(f'训练结束但自动释放 GPU 失败: {release_error}') from release_error
            client.close()
