from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.pipeline.quality import FrameQuality, analyze
from app.pipeline.subtitles import TextDetector


class SubtitleRepairer(Protocol):
    name: str

    def repair(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray: ...


class OpenCVTeleaRepairer:
    """Dependency-free development baseline; not the production AI default."""

    name = 'opencv-telea-baseline'

    def repair(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(image, mask, 5, cv2.INPAINT_TELEA)


@dataclass
class RepairEvidence:
    backend: str
    accepted: bool
    reason: str
    source: str
    mask: str
    output: str
    source_subtitle_risk: float
    output_subtitle_risk: float | None = None
    source_blur: float = 0.0
    output_blur: float | None = None
    outside_mask_mae: float | None = None


def _read(path: Path, flags: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f'无法读取修复输入: {path}')
    return image


def repair_subtitle_frame(
    source: FrameQuality,
    output: Path,
    repairer: SubtitleRepairer,
    detector: TextDetector,
    *,
    max_outside_mask_mae: float = 4.0,
    min_blur_ratio: float = 0.35,
    min_risk_reduction: float = 0.25,
) -> tuple[FrameQuality | None, RepairEvidence]:
    evidence = RepairEvidence(
        backend=repairer.name,
        accepted=False,
        reason='',
        source=source.path.name,
        mask=source.subtitle_mask or '',
        output=output.name,
        source_subtitle_risk=source.subtitle_risk,
        source_blur=source.blur_score,
    )
    if not source.subtitle_mask:
        evidence.reason = 'missing_subtitle_mask'
        return None, evidence

    mask_path = source.path.parent / source.subtitle_mask
    image = _read(source.path, cv2.IMREAD_COLOR)
    mask = _read(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask.shape != image.shape[:2]:
        evidence.reason = 'mask_shape_mismatch'
        return None, evidence

    repaired = repairer.repair(image.copy(), mask.copy())
    if not isinstance(repaired, np.ndarray) or repaired.shape != image.shape or repaired.dtype != np.uint8:
        evidence.reason = 'invalid_repair_output'
        return None, evidence

    outside = mask == 0
    outside_mae = float(np.abs(repaired.astype(np.int16) - image.astype(np.int16))[outside].mean()) if outside.any() else 0.0
    evidence.outside_mask_mae = outside_mae
    if outside_mae > max_outside_mask_mae:
        evidence.reason = 'outside_mask_changed'
        return None, evidence

    output.parent.mkdir(parents=True, exist_ok=True)
    encoded_ok, encoded = cv2.imencode(output.suffix or '.jpg', repaired)
    if not encoded_ok:
        raise RuntimeError(f'无法写入修复图片: {output}')
    encoded.tofile(output)
    quality = analyze(output, detector)
    evidence.output_subtitle_risk = quality.subtitle_risk
    evidence.output_blur = quality.blur_score
    if quality.blur_score < source.blur_score * min_blur_ratio:
        evidence.reason = 'repair_too_blurry'
    elif quality.subtitle_risk > 0.2 or source.subtitle_risk - quality.subtitle_risk < min_risk_reduction:
        evidence.reason = 'subtitle_still_detected'
    else:
        evidence.accepted = True
        evidence.reason = 'passed_quality_gate'
        return quality, evidence
    output.unlink(missing_ok=True)
    return None, evidence


def save_repair_evidence(path: Path, evidence: RepairEvidence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(evidence), ensure_ascii=False, indent=2), encoding='utf8')


def create_subtitle_repairer(backend: str) -> SubtitleRepairer | None:
    if backend == 'none':
        return None
    if backend == 'opencv':
        return OpenCVTeleaRepairer()
    raise ValueError(f'未知字幕修复后端: {backend}')
