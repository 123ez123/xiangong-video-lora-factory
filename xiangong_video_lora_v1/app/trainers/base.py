from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class TrainRequest:
    job_dir: Path
    metadata_csv: Path
    output_name: str
    trigger: str
    progress: Callable[[str, int, str], None] | None = None


@dataclass
class TrainResult:
    output_path: Path | None
    command: list[str]
    backend: str
    dry_run: bool = False


class Trainer(ABC):
    @abstractmethod
    def train(self, req: TrainRequest) -> TrainResult:
        raise NotImplementedError
