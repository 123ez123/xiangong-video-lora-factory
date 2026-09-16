import json

from fastapi.testclient import TestClient

from app.config import settings
from app.jobs import Job, store
from app.main import app


def test_removed_crop_survives_page_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    job = Job(id='crop-draft', mode='style', name='demo', video_filename='input.mp4', status='crop_review')
    store.save(job)
    manifest = {
        'target_width': 1024,
        'target_height': 1024,
        'images': [
            {'output': 'training/frame_0001.jpg'},
            {'output': 'training/frame_0002.jpg'},
        ],
    }
    (store.job_dir(job.id) / 'crops.json').write_text(json.dumps(manifest), encoding='utf8')

    with TestClient(app) as client:
        saved = client.post(f'/api/jobs/{job.id}/crops/draft', json={'deleted': ['training/frame_0002.jpg']})
        reloaded = client.get(f'/api/jobs/{job.id}/crops')

    assert saved.status_code == 200
    assert reloaded.status_code == 200
    assert reloaded.json()['deleted'] == ['training/frame_0002.jpg']


def test_crop_draft_must_leave_one_training_image(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    job = Job(id='crop-draft', mode='style', name='demo', video_filename='input.mp4', status='crop_review')
    store.save(job)
    manifest = {'images': [{'output': 'training/frame_0001.jpg'}]}
    (store.job_dir(job.id) / 'crops.json').write_text(json.dumps(manifest), encoding='utf8')

    with TestClient(app) as client:
        response = client.post(f'/api/jobs/{job.id}/crops/draft', json={'deleted': ['training/frame_0001.jpg']})

    assert response.status_code == 400
    assert response.json()['detail'] == '训练集至少保留一张图片'
