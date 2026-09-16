import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.jobs import Job, store
from app.main import app
from app.pipeline.dataset import build_dataset
from app.pipeline.quality import FrameQuality, analyze


@pytest.fixture(autouse=True)
def isolated_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')


def test_doctor_direct_invocation():
    result = subprocess.run([sys.executable, 'scripts/doctor.py'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_empty_dataset_cannot_train(tmp_path):
    with pytest.raises(ValueError, match='训练帧'):
        build_dataset([], tmp_path, 'style', 'demo')


def test_unicode_image_and_portable_metadata(tmp_path):
    image_path = tmp_path / '动画帧.jpg'
    image = np.random.default_rng(42).integers(0, 255, (160, 240, 3), dtype=np.uint8)
    cv2.imencode('.jpg', image)[1].tofile(image_path)
    q = analyze(image_path)
    ds = build_dataset([q], tmp_path, 'style', 'demo')
    row = next(csv.DictReader(ds.metadata_csv.open(encoding='utf8')))
    assert not Path(row['image']).is_absolute()
    assert (tmp_path / row['image']).is_file()
    assert row['prompt'] == row['caption']


def test_download_contains_dataset(tmp_path):
    job = Job(id='abc', mode='style', name='demo', video_filename='input.mp4', status='dryrun_done')
    store.save(job)
    root = store.job_dir(job.id)
    (root / 'final').mkdir()
    (root / 'final/DRY_RUN.json').write_text('{}')
    (root / 'training').mkdir()
    (root / 'training/frame_0001.jpg').write_bytes(b'fixture')
    (root / 'subtitle_masks').mkdir()
    (root / 'subtitle_masks/scene_00000_0.subtitle-mask.png').write_bytes(b'mask')
    (root / 'metadata.csv').write_text('image,caption\ntraining/frame_0001.jpg,demo\n')
    with TestClient(app) as client:
        response = client.get('/api/jobs/abc/download')
    assert response.status_code == 200
    archive = tmp_path / 'download.zip'
    archive.write_bytes(response.content)
    with zipfile.ZipFile(archive) as z:
        assert 'metadata.csv' in z.namelist()
        assert 'training/frame_0001.jpg' in z.namelist()
        assert 'subtitle_masks/scene_00000_0.subtitle-mask.png' in z.namelist()


def test_standard_dataset_export_is_clean_and_sequential(tmp_path):
    job = Job(
        id='dataset', mode='style', name='demo', video_filename='input.mp4', status='dryrun_done',
        stats={'crop_size': '1024x1024', 'caption_backend': 'deepseek'},
    )
    store.save(job)
    root = store.job_dir(job.id)
    (root / 'training').mkdir()
    (root / 'training/frame_0002.jpg').write_bytes(b'image-two')
    (root / 'training/frame_0005.jpg').write_bytes(b'image-five')
    (root / 'crop_sources').mkdir()
    (root / 'crop_sources/private.jpg').write_bytes(b'not-for-clean-export')
    (root / 'metadata.csv').write_text(
        'image,caption,prompt\n'
        'training/frame_0002.jpg,"trigger, first caption","trigger, first caption"\n'
        'training/frame_0005.jpg,"trigger, second caption","trigger, second caption"\n',
        encoding='utf8',
    )

    with TestClient(app) as client:
        response = client.get('/api/jobs/dataset/dataset')

    assert response.status_code == 200
    archive = tmp_path / 'dataset.zip'
    archive.write_bytes(response.content)
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        assert {'images/0001.jpg', 'images/0001.txt', 'images/0002.jpg', 'images/0002.txt'} <= names
        assert {'metadata.csv', 'metadata.jsonl', 'dataset_manifest.json', 'README.txt'} <= names
        assert not any(name.startswith('crop_sources/') for name in names)
        assert bundle.read('images/0001.txt').decode('utf8') == 'trigger, first caption'
        metadata = bundle.read('metadata.csv').decode('utf-8-sig')
        assert 'images/0001.jpg' in metadata
        assert 'frame_0005.jpg' not in metadata


def test_unfinished_download_is_rejected():
    store.save(Job(id='abc', mode='style', name='demo', video_filename='input.mp4'))
    (store.job_dir('abc') / 'final').mkdir()
    with TestClient(app) as client:
        assert client.get('/api/jobs/abc/download').status_code == 409


def test_restart_marks_interrupted_jobs_failed():
    store.save(Job(id='interrupted', mode='style', name='demo', video_filename='input.mp4', status='running'))
    with TestClient(app) as client:
        assert client.get('/api/jobs/interrupted').json()['status'] == 'failed'


def test_empty_and_oversized_uploads(monkeypatch):
    with TestClient(app) as client:
        assert client.post('/api/jobs', files={'video':('empty.mp4', b'')}).status_code == 400
        monkeypatch.setattr(settings, 'max_upload_mb', 0)
        assert client.post('/api/jobs', files={'video':('big.mp4', b'abc')}).status_code == 413
    assert not list(settings.data_root.glob('*/input/*'))


def test_job_path_cannot_escape():
    with pytest.raises(ValueError):
        store.job_dir('../outside')
    assert store.get('..') is None


def test_scene_detection_reports_video_progress(tmp_path):
    from app.pipeline import video

    path = tmp_path / 'progress.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 90))
    assert writer.isOpened()
    for frame_number in range(30):
        value = 20 if frame_number < 15 else 230
        writer.write(np.full((90, 160, 3), value, dtype=np.uint8))
    writer.release()

    updates = []
    video.detect_scenes(path, progress=lambda current, total: updates.append((current, total)))

    assert updates
    assert updates[-1][0] >= 2.5
    assert 2.5 <= updates[-1][1] <= 3.5


def test_clean_candidate_wins_over_subtitle(monkeypatch, tmp_path):
    from app.pipeline import video
    scores = iter([FrameQuality(tmp_path/'a.jpg', 375, .5, 0),
                   FrameQuality(tmp_path/'b.jpg', 100, 0, 1),
                   FrameQuality(tmp_path/'c.jpg', 375, .5, 2)])
    monkeypatch.setattr(video, 'extract_frame', lambda *a: None)
    monkeypatch.setattr(video, 'analyze', lambda *a: next(scores))
    q = video.best_frame_for_scene(tmp_path/'input.mp4', video.Scene(0, 0, 3), tmp_path)
    assert q.subtitle_risk == 0


def test_unrepaired_subtitle_risk_never_enters_training_dataset(tmp_path):
    clean_path = tmp_path / 'clean.jpg'
    risky_path = tmp_path / 'credits.jpg'
    cv2.imencode('.jpg', np.full((160, 240, 3), 80, dtype=np.uint8))[1].tofile(clean_path)
    cv2.imencode('.jpg', np.full((160, 240, 3), 160, dtype=np.uint8))[1].tofile(risky_path)
    qualities = [
        FrameQuality(clean_path, 100, 0.1, 1),
        FrameQuality(risky_path, 500, 0.9, 2),
    ]

    result = build_dataset(qualities, tmp_path / 'job', 'style', 'demo')

    assert [item.path for item in result.kept] == [clean_path]
    assert result.rejected_subtitle == 1


def test_clean_candidate_never_calls_repairer(monkeypatch, tmp_path):
    from app.pipeline import video

    class Detector:
        name = 'fixture-detector'

    class Repairer:
        name = 'must-not-run'

    scores = iter([FrameQuality(tmp_path/'a.jpg', 100, .8, 0),
                   FrameQuality(tmp_path/'b.jpg', 100, 0, 1),
                   FrameQuality(tmp_path/'c.jpg', 100, .8, 2)])
    monkeypatch.setattr(video, 'extract_frame', lambda *a: None)
    monkeypatch.setattr(video, 'analyze', lambda *a: next(scores))
    monkeypatch.setattr(video, 'repair_subtitle_frame', lambda *a: (_ for _ in ()).throw(AssertionError()))
    q = video.best_frame_for_scene(
        tmp_path/'input.mp4', video.Scene(0, 0, 3), tmp_path, Detector(), Repairer()
    )
    assert q.path.name == 'b.jpg'
    report = json.loads((tmp_path/'scene_00000.json').read_text())
    assert report['selection_strategy'] == 'clean_candidate'


def test_diffsynth_no_weights_is_failure(tmp_path, monkeypatch):
    from app.trainers import diffsynth
    from app.trainers.base import TrainRequest
    train_py = tmp_path / 'examples/qwen_image/model_training/train.py'
    train_py.parent.mkdir(parents=True)
    train_py.touch()
    monkeypatch.setattr(settings, 'diffsynth_root', tmp_path)
    monkeypatch.setattr(diffsynth.shutil, 'which', lambda _: 'accelerate')
    monkeypatch.setattr(diffsynth.subprocess, 'run', lambda *a, **kw: None)
    monkeypatch.setattr(diffsynth, 'validate', lambda *a: None)
    monkeypatch.setattr(diffsynth, 'run_training', lambda *a: None)
    monkeypatch.setattr(diffsynth, '_require_accelerate', lambda: None)
    with pytest.raises(RuntimeError, match='safetensors'):
        diffsynth.DiffSynthQwen2512Trainer().train(TrainRequest(tmp_path, tmp_path/'metadata.csv', 'demo', 'demo'))
