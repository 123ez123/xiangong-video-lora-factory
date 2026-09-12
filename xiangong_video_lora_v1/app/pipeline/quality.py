from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from app.pipeline.subtitles import analyze_text_regions

if TYPE_CHECKING:
    from app.pipeline.subtitles import TextDetector


@dataclass
class FrameQuality:
    path: Path
    blur_score: float
    subtitle_risk: float
    perceptual_hash: int
    subtitle_detector: str = 'heuristic-v1'
    subtitle_mask: str | None = None
    subtitle_repair_status: str = 'not_needed'

    @property
    def composite_score(self) -> float:
        # 清晰度越高越好，字幕风险越低越好。对 blur 做压缩，避免极端值支配评分。
        blur_component = min(self.blur_score / 250.0, 1.5)
        return blur_component - 1.2 * self.subtitle_risk


def blur_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def subtitle_risk(image: np.ndarray) -> float:
    """粗略检测底部硬字幕风险。

    V1 目标不是做 OCR，而是优先从同镜头 3 个候选帧里避开疑似字幕帧。
    对底部 32% 区域寻找高亮、低饱和、文字尺寸的轮廓；返回 0~1 风险值。
    """
    h, w = image.shape[:2]
    y0 = int(h * 0.68)
    roi = image[y0:h]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 常见白/浅色字幕：低饱和 + 高亮
    mask = cv2.inRange(hsv, (0, 0, 175), (179, 95, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    text_like_area = 0.0
    text_like_count = 0
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if ch < max(5, h * 0.012) or ch > h * 0.09:
            continue
        if cw < 3 or cw > w * 0.8:
            continue
        aspect = cw / max(ch, 1)
        if 0.12 <= aspect <= 14:
            text_like_count += 1
            text_like_area += cw * ch

    area_ratio = text_like_area / max(roi.shape[0] * roi.shape[1], 1)
    count_score = min(text_like_count / 30.0, 1.0)
    area_score = min(area_ratio / 0.035, 1.0)
    return float(np.clip(0.58 * count_score + 0.42 * area_score, 0.0, 1.0))


def dhash(image: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def analyze(path: Path, text_detector: 'TextDetector | None' = None) -> FrameQuality:
    # OpenCV imread does not reliably support Unicode paths on Windows.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片: {path}")
    risk = subtitle_risk(image)
    detector_name = 'heuristic-v1'
    mask_name = None
    if text_detector is not None:
        detection = analyze_text_regions(image, text_detector.detect(path), text_detector.name)
        risk = detection.risk
        detector_name = detection.detector
        if detection.regions:
            mask_path = path.with_suffix('.subtitle-mask.png')
            cv2.imencode('.png', detection.mask)[1].tofile(mask_path)
            mask_name = mask_path.name
    return FrameQuality(
        path=path,
        blur_score=blur_score(image),
        subtitle_risk=risk,
        perceptual_hash=dhash(image),
        subtitle_detector=detector_name,
        subtitle_mask=mask_name,
    )
