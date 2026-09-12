from pathlib import Path
import sys

from app.trainers.base import TrainRequest
from app.trainers.diffsynth import DiffSynthQwen2512Trainer


def test_qwen_2512_command_contains_core_flags(tmp_path: Path):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("image,caption\n", encoding="utf-8")
    req = TrainRequest(tmp_path, metadata, "demo_style", "demo")
    cmd = DiffSynthQwen2512Trainer().build_command(req)
    joined = " ".join(cmd)
    assert cmd[:3] == [sys.executable, "-m", "accelerate.commands.launch"]
    assert "--lora_rank" in cmd
    assert "--model_id_with_origin_paths" in cmd
    assert "Qwen/Qwen-Image-2512" in joined
    assert "--use_gradient_checkpointing" in cmd


def test_qwen_2512_uses_split_training(tmp_path: Path):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("image,caption,prompt\n", encoding="utf-8")
    req = TrainRequest(tmp_path, metadata, "demo_style", "demo")
    preprocess, train = DiffSynthQwen2512Trainer().build_commands(req)
    assert preprocess[preprocess.index('--task') + 1] == 'sft:data_process'
    assert '--dataset_metadata_path' in preprocess
    assert 'transformer/diffusion_pytorch_model' in preprocess[preprocess.index('--offload_models') + 1]
    assert train[train.index('--task') + 1] == 'sft:train'
    assert '--dataset_metadata_path' not in train
    assert 'text_encoder' in train[train.index('--offload_models') + 1]
