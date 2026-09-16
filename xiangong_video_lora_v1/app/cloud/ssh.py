from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable


class SSHExecutor:
    def __init__(self, host: str, port: int, user: str, identity_file: Path, timeout: int = 30) -> None:
        if not re.fullmatch(r'[A-Za-z0-9.-]+', host):
            raise ValueError('SSH 主机名无效')
        if not 1 <= int(port) <= 65535:
            raise ValueError('SSH 端口无效')
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', user):
            raise ValueError('SSH 用户名无效')
        identity_file = identity_file.expanduser().resolve()
        if not identity_file.is_file():
            raise ValueError(f'找不到 SSH 私钥: {identity_file}')
        if not shutil.which('ssh') or not shutil.which('scp'):
            raise RuntimeError('本机缺少 OpenSSH ssh/scp 命令')
        self.host, self.port, self.user = host, int(port), user
        self.identity_file, self.timeout = identity_file, timeout

    def _options(self, *, scp: bool = False) -> list[str]:
        return [
            '-i', str(self.identity_file), '-P' if scp else '-p', str(self.port),
            '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
            '-o', f'ConnectTimeout={self.timeout}',
        ]

    @property
    def target(self) -> str:
        return f'{self.user}@{self.host}'

    def run(self, command: str, timeout: int) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(['ssh', *self._options(), self.target, command], text=True,
                                capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'云端命令失败 ({result.returncode}): {result.stderr[-2000:]}')
        return result

    def run_with_heartbeat(self, command: str, timeout: int,
                           heartbeat: Callable[[float], None], interval: float = 10) -> subprocess.CompletedProcess[str]:
        args = ['ssh', *self._options(), self.target, command]
        process = subprocess.Popen(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        started = time.monotonic()
        while True:
            elapsed = time.monotonic() - started
            remaining = timeout - elapsed
            if remaining <= 0:
                process.kill()
                stdout, stderr = process.communicate()
                raise TimeoutError(f'云端命令超时: {stderr[-2000:]}')
            try:
                stdout, stderr = process.communicate(timeout=min(interval, remaining))
                break
            except subprocess.TimeoutExpired:
                heartbeat(elapsed)
        result = subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
        if result.returncode:
            raise RuntimeError(f'云端命令失败 ({result.returncode}): {result.stderr[-2000:]}')
        return result

    def upload(self, sources: list[Path], remote_dir: str, timeout: int) -> None:
        args = ['scp', *self._options(scp=True), '-r', *[str(p.resolve()) for p in sources], f'{self.target}:{remote_dir}/']
        result = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'上传训练数据失败 ({result.returncode}): {result.stderr[-2000:]}')

    def download(self, remote_path: str, local_dir: Path, timeout: int) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(['scp', *self._options(scp=True), '-r', f'{self.target}:{remote_path}', str(local_dir)],
                                text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'下载训练结果失败 ({result.returncode}): {result.stderr[-2000:]}')
