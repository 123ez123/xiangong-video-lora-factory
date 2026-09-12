from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pipeline.quality import analyze
from app.pipeline.subtitles import PaddleOCRTextDetector


def make_fixture(path: Path) -> None:
    canvas = Image.new('RGB', (960, 540), (32, 45, 67))
    draw = ImageDraw.Draw(canvas)
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    try:
        font = ImageFont.truetype(str(font_path), 42) if font_path.exists() else ImageFont.load_default(32)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle((80, 105, 880, 390), fill=(62, 88, 112))
    draw.text((80, 40), 'Scene title', font=font, fill=(180, 205, 225))
    text = '测试字幕  Subtitle 123'
    box = draw.textbbox((0, 0), text, font=font)
    x = (960 - (box[2] - box[0])) // 2
    draw.text((x + 2, 461 + 2), text, font=font, fill=(0, 0, 0), stroke_width=2)
    draw.text((x, 461), text, font=font, fill=(250, 250, 250), stroke_width=1, stroke_fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/subtitle-validation'))
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = args.image or args.output_dir / 'synthetic-subtitle.png'
    if args.image is None:
        make_fixture(image_path)

    started = time.monotonic()
    detector = PaddleOCRTextDetector(device=args.device)
    quality = analyze(image_path, detector)
    elapsed = round(time.monotonic() - started, 3)
    report = {
        'python': platform.python_version(),
        'detector': quality.subtitle_detector,
        'image': str(image_path.resolve()),
        'subtitle_mask': quality.subtitle_mask,
        'subtitle_risk': quality.subtitle_risk,
        'elapsed_seconds_including_model_load': elapsed,
    }
    report_path = args.output_dir / 'report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if quality.subtitle_risk <= 0 or not quality.subtitle_mask:
        raise SystemExit('PaddleOCR 没有在合成图底部检测到字幕')


if __name__ == '__main__':
    main()
