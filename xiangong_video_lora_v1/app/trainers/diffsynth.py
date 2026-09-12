from __future__ import annotations

import shutil
import subprocess
import json
import re
import sys
from pathlib import Path

from app.config import settings
from app.trainers.base import TrainRequest, TrainResult, Trainer
from app.trainers.preflight import validate
from app.trainers.runtime import run_training


def _require_accelerate() -> None:
    try:
        import accelerate  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("当前 Python 环境缺少 accelerate，请先安装 DiffSynth-Studio 训练环境") from exc


class DiffSynthQwen2512Trainer(Trainer):
    """Qwen-Image-2512 LoRA adapter.

    命令结构对齐 ModelScope/DiffSynth-Studio 官方 Qwen-Image-2512 LoRA 示例。
    正式跑前仍需 Codex 对当前仓库 train.py --help 做兼容性验证。
    """

    def _model_spec(self) -> str:
        return (
            f"{settings.base_model_id}:transformer/diffusion_pytorch_model*.safetensors,"
            "Qwen/Qwen-Image:text_encoder/model*.safetensors,"
            "Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors"
        )

    def _common_command(self, req: TrainRequest, dataset_base: Path, output: Path) -> list[str]:
        train_py = settings.diffsynth_root.resolve() / "examples/qwen_image/model_training/train.py"
        output.parent.mkdir(parents=True, exist_ok=True)
        return [
            sys.executable, "-m", "accelerate.commands.launch", str(train_py),
            "--dataset_base_path", str(dataset_base.resolve()),
            "--max_pixels", str(settings.max_pixels),
            "--dataset_repeat", str(settings.dataset_repeat),
            "--model_id_with_origin_paths", self._model_spec(),
            "--learning_rate", str(settings.learning_rate),
            "--num_epochs", str(settings.num_epochs),
            "--remove_prefix_in_ckpt", "pipe.dit.",
            "--output_path", str(output.resolve()),
            "--lora_base_model", "dit",
            "--lora_target_modules",
            "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1",
            "--lora_rank", str(settings.lora_rank),
            "--use_gradient_checkpointing",
            "--dataset_num_workers", str(settings.dataset_num_workers),
            "--find_unused_parameters",
        ]

    def build_commands(self, req: TrainRequest) -> list[list[str]]:
        """Official split-training flow avoids loading all 20B components on GPU together."""
        cache = req.job_dir / "cache" / f"{req.output_name}_features"
        final = req.job_dir / "final" / req.output_name
        preprocess = self._common_command(req, req.job_dir, cache)
        preprocess[preprocess.index("--dataset_repeat") + 1] = "1"
        preprocess += [
            "--dataset_metadata_path", str(req.metadata_csv.resolve()),
            "--task", "sft:data_process",
            "--offload_models", f"{settings.base_model_id}:transformer/diffusion_pytorch_model*.safetensors",
        ]
        train = self._common_command(req, cache, final)
        train += [
            "--task", "sft:train",
            "--offload_models",
            "Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors",
        ]
        return [preprocess, train]

    def build_command(self, req: TrainRequest) -> list[str]:
        """Return the actual optimization stage for command inspection compatibility."""
        return self.build_commands(req)[1]

    def train(self, req: TrainRequest) -> TrainResult:
        train_py = settings.diffsynth_root / "examples/qwen_image/model_training/train.py"
        if not train_py.exists():
            raise RuntimeError(f"找不到 DiffSynth 训练脚本: {train_py}")
        _require_accelerate()

        commands = self.build_commands(req)
        (req.job_dir / 'command.json').write_text(json.dumps(commands, indent=2), encoding='utf8')
        if req.progress:
            req.progress('校验训练环境', 74, '核对 DiffSynth commit 与两阶段命令')
        for index, command in enumerate(commands, 1):
            validate(settings.diffsynth_root.resolve(), settings.diffsynth_commit, command,
                     req.job_dir / f'preflight-stage{index}.json')
        if req.progress:
            req.progress('缓存训练特征', 78, '提取文本与图像特征，降低训练显存峰值')
        run_training(commands[0], settings.diffsynth_root.resolve(), req.job_dir,
                     settings.training_timeout_seconds, 'preprocess.log', 'resources-preprocess.json')
        if req.progress:
            req.progress('训练 LoRA', 88, '特征缓存完成，正在训练 Qwen-Image LoRA')
        run_training(commands[1], settings.diffsynth_root.resolve(), req.job_dir,
                     settings.training_timeout_seconds, 'training.log', 'resources-training.json')
        if req.progress:
            req.progress('校验训练产物', 97, '检查 checkpoint 与 LoRA 张量')

        output = req.job_dir / "final" / req.output_name
        weights = sorted(output.rglob('*.safetensors'), key=lambda p: [
            (0, int(s)) if s.isdigit() else (1, s) for s in re.split(r'(\d+)', p.as_posix())])
        if not weights:
            raise RuntimeError('训练进程结束但没有生成 .safetensors；请检查 training.log')
        from safetensors import safe_open
        for path in weights:
            with safe_open(str(path), framework='numpy') as f:
                if not f.keys() or not any('lora' in key.lower() for key in f.keys()):
                    raise RuntimeError(f'不是有效的 LoRA safetensors: {path.name}')
        # Latest is a download default, not a quality recommendation; retain all epochs.
        return TrainResult(output_path=weights[-1].resolve(), command=commands[1], backend="diffsynth")
