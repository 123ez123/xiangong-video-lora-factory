from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.trainers.base import TrainRequest
from app.trainers.diffsynth import DiffSynthQwen2512Trainer


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train one prepared dataset with the validated DiffSynth flow.')
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--output-name', required=True)
    parser.add_argument('--trigger', required=True)
    args = parser.parse_args()
    dataset = args.dataset_dir.resolve()
    metadata = dataset / 'metadata.csv'
    if not metadata.is_file() or not (dataset / 'training').is_dir():
        raise SystemExit('dataset-dir must contain metadata.csv and training/')
    result = DiffSynthQwen2512Trainer().train(TrainRequest(dataset, metadata, args.output_name, args.trigger))
    print(json.dumps({'output_path': str(result.output_path), 'backend': result.backend}, ensure_ascii=False))
