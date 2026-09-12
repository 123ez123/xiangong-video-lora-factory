from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class TextRegion:
    polygon: list[list[float]]
    confidence: float


@dataclass
class SubtitleDetection:
    risk: float
    mask: np.ndarray
    regions: list[TextRegion]
    detector: str


class TextDetector(Protocol):
    name: str

    def detect(self, image_path: Path) -> list[TextRegion]: ...


def analyze_text_regions(
    image: np.ndarray,
    regions: list[TextRegion],
    detector: str,
    min_confidence: float = 0.45,
    subtitle_band_start: float = 0.55,
) -> SubtitleDetection:
    """Convert text polygons into a subtitle mask and a conservative 0..1 risk."""
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    accepted: list[TextRegion] = []
    weighted_area = 0.0
    for region in regions:
        points = np.asarray(region.polygon, dtype=np.float32)
        if region.confidence < min_confidence or points.shape != (4, 2):
            continue
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        if float(points[:, 1].max()) < height * subtitle_band_start:
            continue
        polygon = np.rint(points).astype(np.int32)
        area = abs(float(cv2.contourArea(polygon)))
        if area < width * height * 0.00003:
            continue
        cv2.fillPoly(mask, [polygon], 255)
        weighted_area += area * region.confidence
        accepted.append(region)

    if accepted:
        pad = max(3, round(min(height, width) * 0.008))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
        mask = cv2.dilate(mask, kernel)
    band_area = width * height * (1.0 - subtitle_band_start)
    area_score = min(weighted_area / max(band_area * 0.035, 1.0), 1.0)
    count_score = min(len(accepted) / 3.0, 1.0)
    risk = float(np.clip(0.68 * area_score + 0.32 * count_score, 0.0, 1.0))
    return SubtitleDetection(risk=risk, mask=mask, regions=accepted, detector=detector)


class PaddleOCRTextDetector:
    """Optional local PaddleOCR 3.x text detector; imported only when configured."""

    name = 'paddleocr-ppocrv5-server-det'

    def __init__(self, device: str = 'cpu') -> None:
        try:
            from paddleocr import TextDetection
        except ImportError as exc:
            raise RuntimeError(
                'SUBTITLE_DETECTOR_BACKEND=paddleocr 需要安装 PaddleOCR 3.x 与匹配的 PaddlePaddle'
            ) from exc
        self._model = TextDetection(model_name='PP-OCRv5_server_det', device=device)

    @staticmethod
    def _payload(result) -> dict:
        if isinstance(result, dict):
            return result.get('res', result)
        payload = getattr(result, 'json', None)
        if callable(payload):
            payload = payload()
        if isinstance(payload, dict):
            return payload.get('res', payload)
        try:
            mapped = dict(result)
        except (TypeError, ValueError) as exc:
            raise RuntimeError('无法解析 PaddleOCR TextDetection 输出') from exc
        return mapped.get('res', mapped)

    def detect(self, image_path: Path) -> list[TextRegion]:
        output = list(self._model.predict(str(image_path), batch_size=1))
        if not output:
            return []
        payload = self._payload(output[0])
        polygons = payload.get('dt_polys', [])
        scores = payload.get('dt_scores', [])
        return [
            TextRegion(np.asarray(polygon, dtype=float).tolist(), float(score))
            for polygon, score in zip(polygons, scores)
        ]


def create_text_detector(backend: str, device: str = 'cpu') -> TextDetector | None:
    if backend == 'heuristic':
        return None
    if backend == 'paddleocr':
        return PaddleOCRTextDetector(device=device)
    raise ValueError(f'未知字幕检测后端: {backend}')
