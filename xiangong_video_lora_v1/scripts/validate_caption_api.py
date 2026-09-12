"""Validate the configured vision Caption API without exposing its secret."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.caption import clean_caption, create_captioner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('images', type=Path, help='Directory containing JPG/PNG/WebP images')
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--mode', choices=('style', 'character'), default='style')
    parser.add_argument('--output', type=Path, default=Path('artifacts/caption-api-validation.json'))
    args = parser.parse_args()
    paths = sorted(path for path in args.images.iterdir()
                   if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})[:args.limit]
    if not paths:
        raise SystemExit('No supported images found')

    engine = create_captioner('deepseek')
    started = time.monotonic()
    results = []
    try:
        for path in paths:
            caption = clean_caption(engine.caption(path, args.mode), 'vlf_validation')
            results.append({'image': path.name, 'caption': caption})
    finally:
        engine.close()
    report = {
        'status': 'passed',
        'backend': engine.name,
        'model_id': engine.model_id,
        'mode': args.mode,
        'image_count': len(results),
        'elapsed_seconds': round(time.monotonic() - started, 2),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
