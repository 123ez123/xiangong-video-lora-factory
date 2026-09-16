from __future__ import annotations

import traceback
import json
import time
import shutil
from pathlib import Path

from app.config import settings
from app.jobs import store
from app.pipeline.dataset import build_dataset
from app.pipeline.caption import caption_dataset
from app.pipeline.video import best_frame_for_scene, detect_scenes
from app.pipeline.quality import analyze
from app.pipeline.subtitles import create_text_detector
from app.pipeline.subtitle_repair import create_subtitle_repairer
from app.trainers.base import TrainRequest
from app.trainers.factory import get_trainer


def _set(job_id: str, stage: str, progress: int, message: str = "", **extra) -> None:
    store.update(job_id, stage=stage, progress=progress, message=message, **extra)


def run_job(job_id: str) -> None:
    job = store.get(job_id)
    if not job:
        return
    job_dir = store.job_dir(job_id)
    video = job_dir / "input" / job.video_filename
    trigger = job.trigger or f"vlf_{job.name.lower().replace(' ', '_')[:24]}"

    if job.source_type == 'images':
        run_image_job(job_id)
        return

    try:
        started = time.monotonic()
        (job_dir / 'config.json').write_text(settings.model_dump_json(indent=2), encoding='utf8')
        store.update(job_id, status="running")
        _set(job_id, "分析视频", 8, "正在识别镜头结构")
        def scene_progress(current: float, total: float) -> None:
            ratio = current / total if total > 0 else 0
            percent = 8 + min(10, int(ratio * 10))
            current_minutes, current_seconds = divmod(int(current), 60)
            total_minutes, total_seconds = divmod(int(total), 60)
            _set(
                job_id,
                "分析视频",
                percent,
                f"已分析 {current_minutes:02d}:{current_seconds:02d} / {total_minutes:02d}:{total_seconds:02d}",
            )

        scenes = detect_scenes(
            video,
            settings.scene_threshold,
            job_dir / 'scenes.json',
            progress=scene_progress,
        )
        store.update(job_id, stats={"scenes": len(scenes)})

        _set(job_id, "抽取候选帧", 20, "每个镜头比较多个时刻，优先避开字幕")
        candidate_dir = job_dir / "candidates"
        text_detector = create_text_detector(
            settings.subtitle_detector_backend, settings.subtitle_detector_device
        )
        subtitle_repairer = create_subtitle_repairer(settings.subtitle_repair_backend)
        qualities = []
        total = max(len(scenes), 1)
        for i, scene in enumerate(scenes):
            qualities.append(best_frame_for_scene(
                video, scene, candidate_dir, text_detector, subtitle_repairer
            ))
            if i % 5 == 0 or i == len(scenes) - 1:
                p = 20 + int(30 * (i + 1) / total)
                _set(job_id, "抽取候选帧", min(p, 50), f"已处理 {i+1}/{len(scenes)} 个镜头")

        _set(job_id, "整理训练集", 58, f"筛选画面并裁切为 {settings.crop_width}×{settings.crop_height}")
        ds = build_dataset(qualities, job_dir, job.mode, trigger)
        subtitle_masks = job_dir / 'subtitle_masks'
        detected_masks = sorted(candidate_dir.glob('*.subtitle-mask.png'))
        if detected_masks:
            subtitle_masks.mkdir(exist_ok=True)
            for mask in detected_masks:
                shutil.copy2(mask, subtitle_masks / mask.name)
        selections = [json.loads(p.read_text(encoding='utf8')) for p in sorted(candidate_dir.glob('scene_*.json'))]
        (job_dir / 'selection.json').write_text(json.dumps({
            'detector': text_detector.name if text_detector else 'bottom-bright-contour-heuristic-v1',
            'scenes': selections,
            'training_sources': [q.path.name for q in ds.kept],
        }, ensure_ascii=False, indent=2), encoding='utf8')
        strategies = [s.get('selection_strategy') for s in selections]
        store.update(job_id, stats={
            "candidate_frames": sum(len(s['candidates']) for s in selections),
            "subtitle_processed": strategies.count('repair_succeeded'),
            "subtitle_repair_failed": strategies.count('repair_failed'),
            "subtitle_detected_candidates": len(detected_masks),
            "selected_frames": len(ds.kept),
            "rejected_blur": ds.rejected_blur,
            "rejected_duplicate": ds.rejected_duplicate,
            "rejected_subtitle": ds.rejected_subtitle,
            "subtitle_flagged": ds.subtitle_flagged,
            "crop_size": f"{settings.crop_width}x{settings.crop_height}",
        })

        store.update(job_id, outputs={"metadata_csv": str(ds.metadata_csv)})
        if settings.crop_review_required:
            store.update(
                job_id,
                status='crop_review',
                stage='检查训练图片',
                progress=65,
                message=f'自动裁切已完成，请检查 {len(ds.kept)} 张 {settings.crop_width}×{settings.crop_height} 训练图片',
            )
            return

        continue_training(job_id)
    except Exception as exc:
        (job_dir / 'failure.log').write_text(traceback.format_exc(), encoding='utf8')
        failed_stage = (store.get(job_id).stage if store.get(job_id) else '处理任务')
        store.update(
            job_id,
            status="failed",
            stage="失败",
            message=str(exc),
            error=traceback.format_exc(),
            stats={'failed_stage': failed_stage},
        )


def run_image_job(job_id: str) -> None:
    job = store.get(job_id)
    if not job:
        return
    job_dir = store.job_dir(job_id)
    trigger = job.trigger or f"vlf_{job.name.lower().replace(' ', '_')[:24]}"
    try:
        (job_dir / 'config.json').write_text(settings.model_dump_json(indent=2), encoding='utf8')
        store.update(job_id, status='running')
        total = len(job.image_filenames)
        if not total:
            raise ValueError('没有收到可处理的图片')
        qualities = []
        for index, filename in enumerate(job.image_filenames, 1):
            _set(job_id, '整理训练集', 20 + int(35 * index / total), f'正在读取图片 {index}/{total}')
            qualities.append(analyze(job_dir / 'input' / filename))

        _set(job_id, '整理训练集', 58, f'正在生成 {settings.crop_width}×{settings.crop_height} 裁切建议')
        ds = build_dataset(qualities, job_dir, job.mode, trigger, preserve_all=True)
        (job_dir / 'selection.json').write_text(json.dumps({
            'method': 'uploaded-images',
            'uploaded': total,
            'training_sources': [q.path.name for q in ds.kept],
        }, ensure_ascii=False, indent=2), encoding='utf8')
        store.update(
            job_id,
            stats={
                'source_type': 'images',
                'uploaded_images': total,
                'selected_frames': len(ds.kept),
                'rejected_blur': 0,
                'rejected_duplicate': 0,
                'rejected_subtitle': 0,
                'subtitle_flagged': 0,
                'crop_size': f'{settings.crop_width}x{settings.crop_height}',
            },
            outputs={'metadata_csv': str(ds.metadata_csv)},
        )
        if settings.crop_review_required:
            store.update(
                job_id,
                status='crop_review',
                stage='检查训练图片',
                progress=65,
                message=f'已导入 {len(ds.kept)} 张图片，请检查固定比例裁切',
            )
            return
        continue_training(job_id)
    except Exception as exc:
        (job_dir / 'failure.log').write_text(traceback.format_exc(), encoding='utf8')
        failed_stage = (store.get(job_id).stage if store.get(job_id) else '导入图片')
        store.update(
            job_id,
            status='failed',
            stage='失败',
            message=str(exc),
            error=traceback.format_exc(),
            stats={'failed_stage': failed_stage},
        )


def continue_training(job_id: str) -> None:
    job = store.get(job_id)
    if not job:
        return
    job_dir = store.job_dir(job_id)
    trigger = job.trigger or f"vlf_{job.name.lower().replace(' ', '_')[:24]}"
    metadata_csv = job_dir / 'metadata.csv'
    try:
        store.update(job_id, status='running', error=None)
        # 人物模式必须先完成角色聚类；在此之前不花费 Caption API 调用。
        if job.mode == "character":
            store.update(
                job_id,
                status="review_required",
                stage="人物训练集待审核",
                progress=65,
                message="尚未接入可靠的动画角色自动聚类。完成角色检测/聚类后再打标和训练。",
                outputs={"metadata_csv": str(metadata_csv)},
            )
            return

        caption_mode = 'style' if job.mode == 'auto' else job.mode
        _set(job_id, "生成图片描述", 69, f"Caption 后端：{settings.caption_backend}")
        caption_result = caption_dataset(
            metadata_csv,
            job_dir,
            caption_mode,
            trigger,
            progress=lambda done, total: _set(
                job_id, "生成图片描述", 69,
                f"正在打标 {done}/{total} · {settings.caption_backend}"
            ),
        )
        store.update(job_id, stats={
            'caption_backend': settings.caption_backend,
            'caption_count': caption_result.count,
            'caption_generated': caption_result.generated,
            'caption_cache_hits': caption_result.cache_hits,
            'caption_review_flagged': caption_result.review_flagged,
            'caption_rejected_text_heavy': caption_result.rejected_text_heavy,
        })
        if settings.caption_review_required:
            store.update(
                job_id,
                status='caption_review',
                stage='检查图片描述',
                progress=72,
                message=(f'已生成 {caption_result.count} 条 Caption，'
                         f'剔除 {caption_result.rejected_text_heavy} 张文字画面，请检查后继续训练'),
            )
            return
        start_model_training(job_id)
    except Exception as exc:
        (job_dir / 'failure.log').write_text(traceback.format_exc(), encoding='utf8')
        failed_stage = (store.get(job_id).stage if store.get(job_id) else '生成图片描述')
        store.update(
            job_id,
            status="failed",
            stage="失败",
            message=str(exc),
            error=traceback.format_exc(),
            stats={'failed_stage': failed_stage},
        )


def start_model_training(job_id: str, trainer=None) -> None:
    job = store.get(job_id)
    if not job:
        return
    job_dir = store.job_dir(job_id)
    metadata_csv = job_dir / 'metadata.csv'
    trigger = job.trigger or f"vlf_{job.name.lower().replace(' ', '_')[:24]}"
    started = time.monotonic()
    try:
        _set(job_id, "准备训练", 75, "生成 Qwen-Image-2512 LoRA 训练任务", status="running")
        trainer = trainer or get_trainer()
        train_req = TrainRequest(
            job_dir=job_dir,
            metadata_csv=metadata_csv,
            output_name=f"{job.name}_{'style' if job.mode == 'auto' else job.mode}",
            trigger=trigger,
            progress=lambda stage, progress, message: _set(job_id, stage, progress, message),
        )

        _set(job_id, "训练 LoRA", 78, f"训练后端：{settings.trainer_backend}")
        result = trainer.train(train_req)

        status = "dryrun_done" if result.dry_run else "completed"
        store.update(job_id, stats={'elapsed_seconds': round(time.monotonic() - started, 2)})
        _set(job_id, "完成", 100, "预处理已完成" if result.dry_run else "LoRA 训练完成")
        store.update(job_id, status=status, outputs={
            "result": str(result.output_path) if result.output_path else "",
            "metadata_csv": str(metadata_csv),
        })
    except Exception as exc:
        (job_dir / 'failure.log').write_text(traceback.format_exc(), encoding='utf8')
        failed_stage = (store.get(job_id).stage if store.get(job_id) else '训练 LoRA')
        store.update(
            job_id,
            status="failed",
            stage="失败",
            message=str(exc),
            error=traceback.format_exc(),
            stats={'failed_stage': failed_stage},
        )
