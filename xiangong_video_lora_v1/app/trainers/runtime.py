"""Bounded subprocess execution with sampled resource evidence (not allocator peaks)."""
import json
import subprocess
import time
from pathlib import Path

import psutil


def run_training(
    command: list[str],
    cwd: Path,
    job_dir: Path,
    timeout: int,
    log_name: str = 'training.log',
    report_name: str = 'resources.json',
) -> None:
    started = time.monotonic()
    report = {'sample_interval_seconds': 1, 'peak_process_tree_rss_bytes': 0,
              'peak_system_used_ram_bytes': 0, 'gpu_samples': [], 'gpu_peaks': {}, 'exit_code': None}
    proc = None
    try:
        with (job_dir / log_name).open('w', encoding='utf8') as log:
            proc = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    parent = psutil.Process(proc.pid)
                    rss = sum(p.memory_info().rss for p in [parent, *parent.children(recursive=True)] if p.is_running())
                    report['peak_process_tree_rss_bytes'] = max(report['peak_process_tree_rss_bytes'], rss)
                except psutil.Error:
                    pass
                report['peak_system_used_ram_bytes'] = max(report['peak_system_used_ram_bytes'], psutil.virtual_memory().used)
                try:
                    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total',
                                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
                    report['gpu_samples'].append({'seconds': round(time.monotonic()-started, 2), 'gpus': gpu.stdout.strip()})
                    for index, line in enumerate(gpu.stdout.strip().splitlines()):
                        name, used, total = [s.strip() for s in line.rsplit(',', 2)]
                        previous = report['gpu_peaks'].get(str(index), {}).get('sampled_peak_used_mib', 0)
                        report['gpu_peaks'][str(index)] = {'name': name, 'total_mib': float(total),
                                                         'sampled_peak_used_mib': max(previous, float(used))}
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    report['gpu_measurement_error'] = str(exc)
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f'训练超过 {timeout} 秒，已停止训练进程')
                time.sleep(1)
            report['exit_code'] = proc.returncode
            if proc.returncode:
                raise RuntimeError(f'训练失败，退出码 {proc.returncode}，详见 {log_name}')
    except BaseException as exc:
        report['error'] = str(exc)
        if proc and proc.poll() is None:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for process in reversed(children + [parent]):
                try:
                    process.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(children + [parent], timeout=5)
            for process in alive:
                try:
                    process.kill()
                except psutil.Error:
                    pass
            proc.wait(timeout=10)
        raise
    finally:
        report['elapsed_seconds'] = round(time.monotonic() - started, 2)
        report['vram_note'] = 'nvidia-smi whole-device sampled usage; includes other processes, may miss transient peaks'
        (job_dir / report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
