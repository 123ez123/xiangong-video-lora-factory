import csv
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import settings
from app.jobs import Job, store
from app.main import app
from app.pipeline.orchestrator import run_image_job


def encoded_image(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode('.png', image)
    assert ok
    return encoded.tobytes()


def test_multiple_images_upload_as_one_image_job(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')

    async def no_worker(_job_id):
        return None

    monkeypatch.setattr('app.main.execute_job', no_worker)
    files = [
        ('images', ('first.png', encoded_image(1), 'image/png')),
        ('images', ('second.png', encoded_image(2), 'image/png')),
    ]
    with TestClient(app) as client:
        response = client.post('/api/jobs', files=files, data={'mode': 'style', 'project_name': 'photos'})

    assert response.status_code == 200
    job = store.get(response.json()['job_id'])
    assert job.source_type == 'images'
    assert job.video_filename == ''
    assert job.image_filenames == ['image_0001.png', 'image_0002.png']
    manifest = json.loads((store.job_dir(job.id) / 'input_manifest.json').read_text(encoding='utf8'))
    assert [item['original_name'] for item in manifest['images']] == ['first.png', 'second.png']


def test_image_job_jumps_directly_to_crop_review_and_preserves_all(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    monkeypatch.setattr(settings, 'crop_review_required', True)
    job = Job(
        id='images', mode='style', name='photos', video_filename='', source_type='images',
        image_filenames=['image_0001.png', 'image_0002.png', 'image_0003.png'],
    )
    store.save(job)
    input_dir = store.job_dir(job.id) / 'input'
    input_dir.mkdir()
    for index, filename in enumerate(job.image_filenames, 1):
        (input_dir / filename).write_bytes(encoded_image(index))

    run_image_job(job.id)

    updated = store.get(job.id)
    assert updated.status == 'crop_review'
    assert updated.progress == 65
    assert updated.stats['selected_frames'] == 3
    crops = json.loads((store.job_dir(job.id) / 'crops.json').read_text(encoding='utf8'))
    assert len(crops['images']) == 3
    with (store.job_dir(job.id) / 'metadata.csv').open(encoding='utf8') as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_upload_rejects_mixed_video_and_images(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    with TestClient(app) as client:
        response = client.post('/api/jobs', files=[
            ('video', ('clip.mp4', b'video', 'video/mp4')),
            ('images', ('frame.png', encoded_image(4), 'image/png')),
        ])
    assert response.status_code == 400
    assert '一个视频' in response.json()['detail']
