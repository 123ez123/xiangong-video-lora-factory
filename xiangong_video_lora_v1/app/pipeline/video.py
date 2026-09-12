from __future__ import annotations

import json
import shutil
import subprocess
import math
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.pipeline.quality import FrameQuality, analyze
from app.pipeline.subtitles import TextDetector
from app.pipeline.subtitle_repair import SubtitleRepairer, repair_subtitle_frame, save_repair_evidence
from app.config import settings


@dataclass
class Scene:
    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=120)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"视频处理失败: {exc.stderr[-4000:]}") from exc


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("需要 FFmpeg/ffprobe，请先安装并加入 PATH")


def probe_duration(video: Path) -> float:
    require_ffmpeg()
    result = _run([
        "ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(video)
    ])
    data = json.loads(result.stdout)
    duration = float(data["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('视频时长无效')
    return duration


def detect_scenes(
    video: Path,
    adaptive_threshold: float = 2.8,
    report: Path | None = None,
    progress: Callable[[float, float], None] | None = None,
) -> list[Scene]:
    """优先 PySceneDetect；不可用/失败则每 3 秒生成一个虚拟镜头。"""
    duration = probe_duration(video)
    fallback_reason = 'No cuts detected; uniform sampling'
    try:
        from scenedetect import AdaptiveDetector, SceneManager, open_video

        source = open_video(str(video))
        frame_rate = max(float(source.frame_rate), 1.0)
        total_seconds = float(source.duration.get_seconds()) if source.duration else duration

        class ProgressAdaptiveDetector(AdaptiveDetector):
            def __init__(self) -> None:
                super().__init__(adaptive_threshold=adaptive_threshold)
                self._last_reported_frame = -int(frame_rate)

            def process_frame(self, frame_num, frame_img):
                cuts = super().process_frame(frame_num, frame_img)
                if progress and frame_num - self._last_reported_frame >= frame_rate:
                    self._last_reported_frame = frame_num
                    progress(min(frame_num / frame_rate, total_seconds), total_seconds)
                return cuts

        manager = SceneManager()
        manager.add_detector(ProgressAdaptiveDetector())
        manager.detect_scenes(video=source)
        pairs = manager.get_scene_list()
        if progress:
            progress(total_seconds, total_seconds)
        scenes = [Scene(i, a.get_seconds(), b.get_seconds()) for i, (a, b) in enumerate(pairs)]
        if scenes:
            if report:
                report.write_text(json.dumps({'method': 'adaptive', 'scenes': [asdict(s) for s in scenes]}, indent=2), encoding='utf8')
            return scenes
    except Exception as exc:
        fallback_reason = f'{type(exc).__name__}: {exc}'

    scenes: list[Scene] = []
    step = 3.0
    t = 0.0
    i = 0
    while t < duration:
        scenes.append(Scene(i, t, min(duration, t + step)))
        t += step
        i += 1
    if progress:
        progress(duration, duration)
    if report:
        report.write_text(json.dumps({'method': 'uniform', 'reason': fallback_reason,
                                     'scenes': [asdict(s) for s in scenes]}, indent=2), encoding='utf8')
    return scenes


def extract_frame(video: Path, timestamp: float, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{timestamp:.3f}", "-i", str(video),
        "-frames:v", "1", "-q:v", "2", str(out),
    ])


def best_frame_for_scene(
    video: Path,
    scene: Scene,
    candidate_dir: Path,
    text_detector: TextDetector | None = None,
    subtitle_repairer: SubtitleRepairer | None = None,
) -> FrameQuality:
    # 避免正好踩在剪辑点上。
    if scene.duration < 0.25:
        positions = [scene.start + scene.duration * 0.5]
    else:
        positions = [scene.start + scene.duration * p for p in (0.25, 0.50, 0.75)]

    qualities: list[FrameQuality] = []
    for j, ts in enumerate(positions):
        path = candidate_dir / f"scene_{scene.index:05d}_{j}.jpg"
        extract_frame(video, ts, path)
        qualities.append(analyze(path, text_detector))

    clear = [q for q in qualities if q.blur_score >= settings.blur_threshold]
    clean = [q for q in clear if q.subtitle_risk < settings.subtitle_risk_threshold]
    selected = max(clean or clear or qualities, key=lambda q: q.composite_score)
    strategy = 'clean_candidate' if clean else 'subtitle_flagged'
    repair_evidence = None
    all_subtitled = bool(text_detector) and all(
        q.subtitle_risk >= settings.subtitle_risk_threshold for q in qualities
    )
    if all_subtitled and subtitle_repairer is None:
        selected.subtitle_repair_status = 'required'
        strategy = 'repair_required'
    elif all_subtitled and subtitle_repairer is not None:
        repaired_path = candidate_dir.parent / 'repairs' / f'scene_{scene.index:05d}.jpg'
        repaired, repair_evidence = repair_subtitle_frame(
            selected, repaired_path, subtitle_repairer, text_detector
        )
        save_repair_evidence(
            candidate_dir.parent / 'repairs' / f'scene_{scene.index:05d}.json', repair_evidence
        )
        if repaired is not None:
            repaired.subtitle_repair_status = 'passed'
            selected = repaired
            strategy = 'repair_succeeded'
        else:
            selected.subtitle_repair_status = 'failed'
            strategy = 'repair_failed'
    report = {'scene': asdict(scene), 'candidates': [
        {**asdict(q), 'path': q.path.name, 'selected': q is selected,
         'timestamp': ts} for q, ts in zip(qualities, positions)],
         'selection_strategy': strategy,
         'selected_path': selected.path.name,
         'repair': asdict(repair_evidence) if repair_evidence else None}
    (candidate_dir / f'scene_{scene.index:05d}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return selected
