import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from app.config import settings
from app.jobs import Job, store
from app.main import app
from app.trainers import diffsynth
from app.trainers.base import TrainRequest
from app.trainers.preflight import validate
from app.trainers.runtime import run_training


def test_runtime_records_real_process_failure(tmp_path):
    with pytest.raises(RuntimeError, match='7'):
        run_training([sys.executable, '-c', 'print("failure evidence"); raise SystemExit(7)'], tmp_path, tmp_path, 10)
    assert 'failure evidence' in (tmp_path/'training.log').read_text(encoding='utf8')
    assert json.loads((tmp_path/'resources.json').read_text(encoding='utf8'))['exit_code'] == 7


def test_runtime_stops_timeout(tmp_path):
    with pytest.raises(TimeoutError):
        run_training([sys.executable, '-c', 'import time; time.sleep(60)'], tmp_path, tmp_path, 0)
    report = json.loads((tmp_path/'resources.json').read_text(encoding='utf8'))
    assert report['elapsed_seconds'] < 15
    assert 'error' in report


def test_preflight_rejects_wrong_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout='wrong'))
    with pytest.raises(RuntimeError, match='commit'):
        validate(tmp_path, 'expected', [], tmp_path/'preflight.json')
    assert not json.loads((tmp_path/'preflight.json').read_text(encoding='utf8'))['validated']


def test_preflight_executes_help_and_rejects_unsupported(tmp_path, monkeypatch):
    script = tmp_path/'examples/qwen_image/model_training/train.py'
    script.parent.mkdir(parents=True)
    script.write_text('data["prompt"]')
    example = script.parent/'lora/Qwen-Image-2512.sh'
    example.parent.mkdir()
    example.write_text('train.py --lora_rank 32')
    calls = []
    def fake_run(args, **kw):
        calls.append(args)
        stdout = 'expected' if 'rev-parse' in args else '' if 'status' in args else '--lora_rank'
        return subprocess.CompletedProcess(args, 0, stdout=stdout)
    monkeypatch.setattr(subprocess, 'run', fake_run)
    with pytest.raises(RuntimeError, match='不支持'):
        validate(tmp_path, 'expected', ['accelerate', 'launch', str(script.resolve()), '--bad'], tmp_path/'preflight.json')
    assert [sys.executable, str(script.resolve()), '--help'] in calls
    assert json.loads((tmp_path/'preflight.json').read_text(encoding='utf8'))['unsupported_flags'] == ['--bad']


def test_checkpoint_selection_and_download_fixture(tmp_path, monkeypatch):
    # Small synthetic tensors validate file handling only, NOT trained LoRA quality.
    monkeypatch.setattr(settings, 'data_root', tmp_path/'jobs')
    upstream = tmp_path/'diffsynth'
    script = upstream/'examples/qwen_image/model_training/train.py'
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setattr(settings, 'diffsynth_root', upstream)
    monkeypatch.setattr(diffsynth.shutil, 'which', lambda _: 'accelerate')
    monkeypatch.setattr(diffsynth, 'validate', lambda *a: None)
    monkeypatch.setattr(diffsynth, '_require_accelerate', lambda: None)
    job = Job(id='weights', mode='style', name='demo', video_filename='input.mp4')
    store.save(job)
    root = store.job_dir(job.id)
    def fake_train(*args):
        output = root/'final/demo'
        output.mkdir(parents=True)
        for epoch in [2, 10]:
            save_file({'layer.lora_A.weight': np.ones((2, 2), dtype=np.float32)}, str(output/f'epoch-{epoch}.safetensors'))
    calls = 0
    def staged_fake_train(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            (root/'cache/demo_features').mkdir(parents=True)
        else:
            fake_train()
    monkeypatch.setattr(diffsynth, 'run_training', staged_fake_train)
    progress = []
    result = diffsynth.DiffSynthQwen2512Trainer().train(
        TrainRequest(root, root/'metadata.csv', 'demo', 'demo', lambda *args: progress.append(args))
    )
    assert result.output_path.name == 'epoch-10.safetensors'
    assert [item[1] for item in progress] == [74, 78, 88, 97]
    assert len(list((root/'final/demo').glob('*.safetensors'))) == 2
    store.update(job.id, status='completed', outputs={'result': str(result.output_path)})
    with TestClient(app) as client:
        response = client.get('/api/jobs/weights/lora')
        assert response.status_code == 200
        assert response.content == result.output_path.read_bytes()
        store.update(job.id, outputs={'result': str(tmp_path/'outside.safetensors')})
        assert client.get('/api/jobs/weights/lora').status_code == 404
