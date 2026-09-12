import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings
from app.trainers.base import TrainRequest
from app.trainers.diffsynth import DiffSynthQwen2512Trainer
from app.trainers.preflight import validate

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-dir', type=Path, default=Path('artifacts/cloud-preflight'))
    args = parser.parse_args()
    req = TrainRequest(args.report_dir, args.report_dir/'metadata.csv', 'smoke_style', 'smoke')
    commands = DiffSynthQwen2512Trainer().build_commands(req)
    for index, command in enumerate(commands, 1):
        validate(settings.diffsynth_root.resolve(), settings.diffsynth_commit,
                 command, args.report_dir/f'preflight-stage{index}.json')
    print('Both split-training stages passed CLI validation. GPU training still needs a real smoke run.')
