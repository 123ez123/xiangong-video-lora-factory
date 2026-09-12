"""Fail closed on unvalidated DiffSynth checkout or CLI; does not load weights."""
import json
import re
import subprocess
import sys
from pathlib import Path


def validate(root: Path, expected_commit: str, command: list[str], report: Path) -> dict:
    report.parent.mkdir(parents=True, exist_ok=True)
    result = {'validated': False, 'expected_commit': expected_commit, 'python': sys.version}
    try:
        if not root.is_dir():
            raise RuntimeError(f'DiffSynth 尚未安装: {root}')
        def run(args):
            return subprocess.run(args, cwd=root, capture_output=True, text=True,
                                  encoding='utf8', errors='replace', check=True, timeout=120).stdout
        result['commit'] = run(['git', 'rev-parse', 'HEAD']).strip()
        if not expected_commit or result['commit'] != expected_commit:
            raise RuntimeError('DiffSynth commit 与固定版本不一致')
        if run(['git', 'status', '--porcelain', '--untracked-files=no']).strip():
            raise RuntimeError('DiffSynth 存在已修改的跟踪文件，必须重新验证')
        script = root / 'examples/qwen_image/model_training/train.py'
        help_text = run([sys.executable, str(script.resolve()), '--help'])
        (report.parent / 'train-help.txt').write_text(help_text, encoding='utf8')
        example = root / 'examples/qwen_image/model_training/lora/Qwen-Image-2512.sh'
        official = example.read_text(encoding='utf8')
        (report.parent / 'official-Qwen-Image-2512.sh').write_text(official, encoding='utf8')
        expected_flags = {arg for arg in command[command.index(str(script.resolve()))+1:] if arg.startswith('--')}
        supported = set(re.findall(r'--[a-zA-Z0-9_]+', help_text))
        result['unsupported_flags'] = sorted(expected_flags - supported)
        result['official_flags'] = sorted(set(re.findall(r'--[a-zA-Z0-9_]+', official)))
        result['command'] = command
        if result['unsupported_flags']:
            raise RuntimeError(f"当前 train.py 不支持参数: {result['unsupported_flags']}")
        # Upstream training module explicitly consumes prompt, not caption.
        if 'data["prompt"]' not in script.read_text(encoding='utf8'):
            raise RuntimeError('上游数据格式已变更，需重新核对 prompt 映射')
        result['validated'] = True
        return result
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
