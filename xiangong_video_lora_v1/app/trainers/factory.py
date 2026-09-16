from app.config import settings
from app.trainers.base import Trainer
from app.trainers.diffsynth import DiffSynthQwen2512Trainer
from app.trainers.dryrun import DryRunTrainer
from app.trainers.xiangong import XiangongCloudTrainer


def get_trainer() -> Trainer:
    backend = settings.trainer_backend.strip().lower()
    if backend == "dryrun":
        return DryRunTrainer()
    if backend == "diffsynth":
        return DiffSynthQwen2512Trainer()
    if backend == "xiangong":
        return XiangongCloudTrainer()
    raise ValueError(f"未知 TRAINER_BACKEND: {settings.trainer_backend}")
