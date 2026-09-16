from __future__ import annotations

import json
import threading
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings


@dataclass
class Job:
    id: str
    mode: str
    name: str
    video_filename: str
    trigger: str = ""
    source_type: str = "video"
    image_filenames: list[str] = field(default_factory=list)
    status: str = "queued"
    stage: str = "等待处理"
    progress: int = 0
    message: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    stats: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    error: str | None = None


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()

    def job_dir(self, job_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", job_id):
            raise ValueError("Invalid job id")
        return settings.data_root / job_id

    def _path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def save(self, job: Job) -> Job:
        with self._lock:
            job.updated_at = datetime.now(timezone.utc).isoformat()
            d = self.job_dir(job.id)
            d.mkdir(parents=True, exist_ok=True)
            temp = d / 'job.json.tmp'
            temp.write_text(json.dumps(asdict(job), ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(self._path(job.id))
        return job

    def get(self, job_id: str) -> Job | None:
        try:
            p = self._path(job_id)
        except ValueError:
            return None
        with self._lock:
            if not p.exists():
                return None
            data = json.loads(p.read_text(encoding="utf-8"))
            return Job(**data)

    def update(self, job_id: str, **changes: Any) -> Job:
        with self._lock:
            job = self.get(job_id)
            if not job:
                raise KeyError(job_id)
            for key, value in changes.items():
                if key == "stats" and isinstance(value, dict):
                    job.stats.update(value)
                elif key == "outputs" and isinstance(value, dict):
                    job.outputs.update(value)
                else:
                    setattr(job, key, value)
            return self.save(job)


store = JobStore()
