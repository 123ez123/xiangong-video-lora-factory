from __future__ import annotations

import csv
import json
import shutil
from dataclasses import replace
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.pipeline.quality import FrameQuality, hamming
from app.pipeline.crop import CropRecord, crop_image


@dataclass
class DatasetResult:
    training_dir: Path
    metadata_csv: Path
    kept: list[FrameQuality]
    rejected_blur: int
    rejected_duplicate: int
    rejected_subtitle: int
    subtitle_flagged: int
    crops: list[CropRecord]


def _caption(mode: str, trigger: str) -> str:
    # V1 可训练占位；后续由 Qwen-VL Captioner 替换。
    if mode == "style":
        return f"{trigger}, animated film frame, cinematic composition, consistent visual style"
    if mode == "character":
        return f"{trigger}, character reference frame, animated film still"
    return f"{trigger}, animated film frame"


def build_dataset(
    qualities: list[FrameQuality],
    job_dir: Path,
    mode: str,
    trigger: str,
    preserve_all: bool = False,
) -> DatasetResult:
    limit = settings.max_style_frames if mode in {"style", "auto"} else settings.max_character_frames
    training = job_dir / "training"
    training.mkdir(parents=True, exist_ok=True)
    crop_sources = job_dir / 'crop_sources'
    crop_sources.mkdir(parents=True, exist_ok=True)

    # 未修复的字幕会直接污染 LoRA；宁可减少训练帧，也不把高风险帧放入数据集。
    ordered = qualities if preserve_all else sorted(qualities, key=lambda q: q.composite_score, reverse=True)
    kept: list[FrameQuality] = []
    hashes: list[int] = []
    rejected_blur = 0
    rejected_duplicate = 0
    rejected_subtitle = 0
    subtitle_flagged = 0

    for q in ordered:
        if not preserve_all and q.subtitle_repair_status in {'required', 'failed'}:
            rejected_subtitle += 1
            continue
        if not preserve_all and q.blur_score < settings.blur_threshold:
            rejected_blur += 1
            continue
        if (not preserve_all and q.subtitle_risk >= settings.subtitle_risk_threshold
                and q.subtitle_repair_status != 'passed'):
            rejected_subtitle += 1
            subtitle_flagged += 1
            continue
        if not preserve_all and any(hamming(q.perceptual_hash, old) <= 5 for old in hashes):
            rejected_duplicate += 1
            continue
        kept.append(q)
        hashes.append(q.perceptual_hash)
        if len(kept) >= limit:
            break

    if not kept:
        raise ValueError("没有有效训练帧：候选帧为空、模糊、重复或字幕修复未通过")
    metadata = job_dir / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "caption", "prompt"])
        crops: list[CropRecord] = []
        for i, q in enumerate(kept, 1):
            dst = training / f"frame_{i:04d}.jpg"
            source = crop_sources / f"frame_{i:04d}_source.jpg"
            shutil.copy2(q.path, source)
            crop = crop_image(source, dst, settings.crop_width, settings.crop_height)
            crops.append(replace(
                crop,
                source=source.relative_to(job_dir).as_posix(),
                output=dst.relative_to(job_dir).as_posix(),
            ))
            caption = _caption("style" if mode == "auto" else mode, trigger)
            writer.writerow([dst.relative_to(job_dir).as_posix(), caption, caption])
    (job_dir / 'crops.json').write_text(json.dumps({
        'target_width': settings.crop_width,
        'target_height': settings.crop_height,
        'strategy': 'content-aware-v1',
        'images': [crop.to_dict() for crop in crops],
    }, ensure_ascii=False, indent=2), encoding='utf8')

    return DatasetResult(
        training_dir=training,
        metadata_csv=metadata,
        kept=kept,
        rejected_blur=rejected_blur,
        rejected_duplicate=rejected_duplicate,
        rejected_subtitle=rejected_subtitle,
        subtitle_flagged=subtitle_flagged,
        crops=crops,
    )
