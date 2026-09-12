"""Build a source release without local environments, jobs, caches, or secrets."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


EXCLUDED_PARTS = {'.git', '.venv', '__pycache__', '.pytest_cache'}
EXCLUDED_ROOTS = {'artifacts'}


def included(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    if path.parent == root and path.suffix.lower() == '.zip':
        return False
    if any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    if relative.parts and relative.parts[0] in EXCLUDED_ROOTS:
        return False
    if relative.as_posix().startswith('data/jobs/') and relative.name != '.gitkeep':
        return False
    if relative.name == '.env' or path.suffix == '.pyc':
        return False
    return path.is_file()


def build(output: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = output.resolve()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.resolve() != output and included(path, root):
                archive.write(path, path.relative_to(root).as_posix())
    print(output)
    print(f'{output.stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', nargs='?', type=Path, default=Path('xiangong_video_lora_phase2.zip'))
    build(parser.parse_args().output)
