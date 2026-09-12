"""Deterministic synthetic cuts, motion, duplicate shots and intermittent subtitles."""
import subprocess
from pathlib import Path

import cv2
import numpy as np


def generate(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-pix_fmt', 'bgr24', '-s', '640x360', '-r', '12', '-i', '-',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for scene in range(12):
            rng = np.random.default_rng(scene if scene < 10 else scene - 10)
            base = np.full((360, 640, 3), rng.integers(20, 130, 3), dtype=np.uint8)
            for _ in range(65):
                x, y = rng.integers([0, 0], [640, 290])
                color = tuple(int(c) for c in rng.integers(30, 255, 3))
                cv2.rectangle(base, (int(x), int(y)), (int(x)+30, int(y)+30), color, -1)
            for frame in range(36):
                img = base.copy()
                cv2.circle(img, (180 + frame // 3, 140), 45, (100, 200, 240), -1)
                if frame < 14 or frame > 24:
                    cv2.putText(img, 'A short subtitle for testing', (70, 325), cv2.FONT_HERSHEY_SIMPLEX,
                                .8, (245, 245, 245), 2, cv2.LINE_AA)
                proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError('FFmpeg fixture generation failed')


if __name__ == '__main__':
    generate(Path('artifacts/smoke.mp4'))
