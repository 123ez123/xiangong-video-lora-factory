from __future__ import annotations

import json
from pathlib import Path

from app.trainers.base import TrainRequest, TrainResult, Trainer


class DryRunTrainer(Trainer):
    def train(self, req: TrainRequest) -> TrainResult:
        result_dir = req.job_dir / "final"
        result_dir.mkdir(parents=True, exist_ok=True)
        manifest = result_dir / "DRY_RUN.json"
        manifest.write_text(json.dumps({
            "status": "dry-run",
            "message": "预处理已完成。请在仙宫云配置 TRAINER_BACKEND=diffsynth 后执行真实训练。",
            "metadata_csv": "../metadata.csv",
            "output_name": req.output_name,
            "trigger": req.trigger,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return TrainResult(output_path=manifest, command=[], backend="dryrun", dry_run=True)
