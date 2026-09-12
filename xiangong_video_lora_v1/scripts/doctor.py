import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings


def mark(ok: bool) -> str:
    return "[OK]" if ok else "[MISSING]"


print(f"{mark(bool(shutil.which('ffmpeg')))} ffmpeg")
print(f"{mark(bool(shutil.which('ffprobe')))} ffprobe")
print(f"{mark(bool(shutil.which('accelerate')))} accelerate")
train_py = settings.diffsynth_root / 'examples/qwen_image/model_training/train.py'
print(f"{mark(train_py.exists())} DiffSynth train.py: {train_py}")
print(f"Trainer backend: {settings.trainer_backend}")
print(f"Base model: {settings.base_model_id}")
print(f"Caption backend: {settings.caption_backend}")
required = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
if settings.trainer_backend == 'diffsynth':
    required = required and train_py.exists() and bool(shutil.which('accelerate'))
elif settings.trainer_backend != 'dryrun':
    required = False
if settings.caption_backend == 'deepseek' and not settings.deepseek_api_key.get_secret_value():
    print('[MISSING] DEEPSEEK_API_KEY')
    required = False
raise SystemExit(0 if required else 1)
