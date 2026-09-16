from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np


@dataclass(frozen=True)
class CropRecord:
    source: str
    output: str
    source_width: int
    source_height: int
    x: int
    y: int
    width: int
    height: int
    target_width: int
    target_height: int
    strategy: str = "content-aware-v1"

    def to_dict(self) -> dict:
        return asdict(self)


def _content_map(image: np.ndarray) -> np.ndarray:
    """Return a small saliency map for deterministic composition cropping.

    This follows the same broad idea as smartcrop.js: reward detail and colour,
    then evaluate candidate windows. It intentionally has no person detector.
    """
    proxy = image
    scale = min(1.0, 512.0 / max(image.shape[:2]))
    if scale < 1.0:
        proxy = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
    edges = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)).astype(np.float32)
    saturation = cv2.cvtColor(proxy, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    score = edges * 0.72 + saturation * 0.28
    return cv2.GaussianBlur(score, (0, 0), 2.0)


def suggest_crop(image: np.ndarray, target_width: int, target_height: int) -> tuple[int, int, int, int]:
    if target_width <= 0 or target_height <= 0:
        raise ValueError("裁切尺寸必须大于 0")
    height, width = image.shape[:2]
    target_ratio = target_width / target_height
    source_ratio = width / height

    if source_ratio > target_ratio:
        crop_h = height
        crop_w = max(1, min(width, round(height * target_ratio)))
    else:
        crop_w = width
        crop_h = max(1, min(height, round(width / target_ratio)))

    saliency = _content_map(image)
    sy = saliency.shape[0] / height
    sx = saliency.shape[1] / width
    scaled_w = max(1, round(crop_w * sx))
    scaled_h = max(1, round(crop_h * sy))
    integral = cv2.integral(saliency)

    best: tuple[float, int, int, int] | None = None
    steps = 41
    xs = np.linspace(0, width - crop_w, steps, dtype=int) if width > crop_w else np.array([0])
    ys = np.linspace(0, height - crop_h, steps, dtype=int) if height > crop_h else np.array([0])
    for y in np.unique(ys):
        for x in np.unique(xs):
            px, py = round(x * sx), round(y * sy)
            x2 = min(px + scaled_w, saliency.shape[1])
            y2 = min(py + scaled_h, saliency.shape[0])
            energy = integral[y2, x2] - integral[py, x2] - integral[y2, px] + integral[py, px]
            # A weak centre prior prevents unstable jumps when two regions score alike.
            cx = (x + crop_w / 2) / width - 0.5
            cy = (y + crop_h / 2) / height - 0.5
            score = float(energy) / max((x2 - px) * (y2 - py), 1) - 3.0 * (cx * cx + cy * cy)
            candidate = (score, -abs(x - (width - crop_w) // 2) - abs(y - (height - crop_h) // 2), x, y)
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    return int(best[2]), int(best[3]), crop_w, crop_h


def crop_image(source: Path, output: Path, target_width: int, target_height: int) -> CropRecord:
    image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取裁切源图片: {source}")
    source_h, source_w = image.shape[:2]
    x, y, width, height = suggest_crop(image, target_width, target_height)
    cropped = image[y:y + height, x:x + width]
    resized = cv2.resize(cropped, (target_width, target_height), interpolation=(
        cv2.INTER_AREA if width >= target_width and height >= target_height else cv2.INTER_LANCZOS4
    ))
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f"无法编码裁切图片: {source}")
    encoded.tofile(output)
    return CropRecord(
        source=source.as_posix(),
        output=output.as_posix(),
        source_width=source_w,
        source_height=source_h,
        x=x,
        y=y,
        width=width,
        height=height,
        target_width=target_width,
        target_height=target_height,
    )


def apply_crop_manifest(job_dir: Path, submitted: list[dict], deleted: list[str] | None = None) -> dict:
    manifest_path = job_dir / 'crops.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    existing = {item['output']: item for item in manifest['images']}
    received = {str(item.get('output', '')): item for item in submitted}
    deleted_list = [str(item) for item in (deleted or [])]
    deleted_set = set(deleted_list)
    if len(received) != len(submitted) or len(deleted_set) != len(deleted_list):
        raise ValueError('每张裁切图片只能提交一次')
    if set(received) & deleted_set or set(received) | deleted_set != set(existing):
        raise ValueError('必须保留或删除全部裁切图片，且每张只能出现一次')
    if not received:
        raise ValueError('训练集至少保留一张图片')

    target_width = int(manifest['target_width'])
    target_height = int(manifest['target_height'])
    target_ratio = target_width / target_height
    updated = []
    for output_name, original in existing.items():
        if output_name in deleted_set:
            continue
        item = received[output_name]
        source = (job_dir / original['source']).resolve()
        output = (job_dir / output_name).resolve()
        if not source.is_relative_to(job_dir.resolve()) or not output.is_relative_to(job_dir.resolve()):
            raise ValueError('非法裁切路径')
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'无法读取裁切源图片: {original["source"]}')
        source_h, source_w = image.shape[:2]
        x, y, width, height = (int(item.get(k, -1)) for k in ('x', 'y', 'width', 'height'))
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > source_w or y + height > source_h:
            raise ValueError(f'裁切框超出图片范围: {output_name}')
        if abs(width / height - target_ratio) > 0.01:
            raise ValueError(f'裁切框比例不正确: {output_name}')
        cropped = image[y:y + height, x:x + width]
        resized = cv2.resize(cropped, (target_width, target_height), interpolation=(
            cv2.INTER_AREA if width >= target_width and height >= target_height else cv2.INTER_LANCZOS4
        ))
        ok, encoded = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f'无法保存裁切图片: {output_name}')
        encoded.tofile(output)
        updated.append({**original, 'x': x, 'y': y, 'width': width, 'height': height,
                        'strategy': 'review-confirmed-v1'})

    manifest['images'] = updated
    manifest['strategy'] = 'review-confirmed-v1'
    manifest['manual_removed'] = sorted(deleted_set)

    metadata_path = job_dir / 'metadata.csv'
    rows = list(csv.DictReader(metadata_path.open(encoding='utf8')))
    if {row['image'] for row in rows} != set(existing):
        raise ValueError('裁切记录与训练数据不一致')
    temporary = metadata_path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image', 'caption', 'prompt'])
        writer.writeheader()
        writer.writerows(row for row in rows if row['image'] in received)
    temporary.replace(metadata_path)

    selection_path = job_dir / 'selection.json'
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding='utf8'))
        sources = selection.get('training_sources', [])
        if len(sources) == len(existing):
            existing_order = [item['output'] for item in json.loads(manifest_path.read_text(encoding='utf8'))['images']]
            selection['training_sources'] = [
                source for output, source in zip(existing_order, sources) if output in received
            ]
            selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf8')

    for output_name in deleted_set:
        original = existing[output_name]
        for relative in (original['output'], original['source']):
            source = (job_dir / relative).resolve()
            if not source.is_relative_to(job_dir.resolve()):
                raise ValueError('非法删除路径')
            if source.is_file():
                target = job_dir / 'rejected_manual' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(target))

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    return manifest
