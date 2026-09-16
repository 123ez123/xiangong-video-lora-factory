from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from safetensors.numpy import save_file

from app.cloud.xiangong import XiangongAPIError, XiangongClient
from app.cloud.ssh import SSHExecutor
from app.config import settings
from app.jobs import Job, store
from app.main import app
from app.trainers.base import TrainRequest
from app.trainers.xiangong import XiangongCloudTrainer


def test_xiangong_client_uses_official_bearer_api():
    requests = []

    def handler(request: httpx.Request):
        requests.append(request)
        if request.url.path == '/open/instances':
            return httpx.Response(200, json={'success': True, 'code': 0, 'data': {'list': [{'id': 'abc'}]}})
        return httpx.Response(200, json={'success': True, 'code': 0})

    with XiangongClient('secret-token', transport=httpx.MockTransport(handler)) as client:
        assert client.list_instances() == [{'id': 'abc'}]
        client.shutdown_release_gpu('abc')

    assert requests[0].headers['authorization'] == 'Bearer secret-token'
    assert requests[1].url.path == '/open/instance/shutdown_release_gpu'
    assert requests[1].read() == b'{"id":"abc"}'


def test_xiangong_client_surfaces_api_errors():
    transport = httpx.MockTransport(lambda _request: httpx.Response(
        200, json={'success': False, 'code': 403, 'msg': 'token invalid'}))
    with XiangongClient('bad-token', transport=transport) as client:
        with pytest.raises(XiangongAPIError, match='token invalid'):
            client.whoami()


def test_scp_uses_uppercase_port_flag(tmp_path, monkeypatch):
    key = tmp_path / 'id_ed25519'
    key.write_text('fixture')
    source = tmp_path / 'metadata.csv'
    source.write_text('fixture')
    monkeypatch.setattr('app.cloud.ssh.shutil.which', lambda _name: 'available')
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return __import__('subprocess').CompletedProcess(command, 0, '', '')

    monkeypatch.setattr('app.cloud.ssh.subprocess.run', fake_run)
    SSHExecutor('gpu.example.com', 5522, 'root', key).upload([source], '/tmp/job', 60)
    assert '-P' in calls[0]
    assert calls[0][calls[0].index('-P') + 1] == '5522'


class FakeClient:
    fail_boot = False

    def __init__(self):
        self.calls = []

    def get_instance(self, instance_id):
        self.calls.append(('get', instance_id))
        return {'status': 'shutdown', 'ssh_domain': 'gpu.example.com', 'ssh_port': '5522', 'ssh_user': 'root'}

    def boot(self, instance_id):
        self.calls.append(('boot', instance_id))
        if self.fail_boot:
            raise XiangongAPIError('可用GPU不足，请稍后重新尝试')

    def wait_for_status(self, instance_id, accepted, _timeout, progress=None):
        status = 'running' if accepted == {'running'} else 'shutdown'
        value = {'status': status}
        if progress:
            progress(value)
        self.calls.append(('wait', status))
        return value

    def shutdown_release_gpu(self, instance_id):
        self.calls.append(('release', instance_id))

    def close(self):
        self.calls.append(('close',))


class FakeExecutor:
    fail_training = False

    def __init__(self, *_args, **_kwargs):
        self.calls = []

    def run(self, command, timeout):
        self.calls.append(('run', command, timeout))
        if self.fail_training and 'train_dataset.py' in command:
            raise RuntimeError('remote failed')
        return __import__('subprocess').CompletedProcess(command, 0, '', '')

    def run_with_heartbeat(self, command, timeout, heartbeat, interval=10):
        self.calls.append(('run_with_heartbeat', command, timeout, interval))
        heartbeat(10)
        if self.fail_training and 'train_dataset.py' in command:
            raise RuntimeError('remote failed')
        return __import__('subprocess').CompletedProcess(command, 0, '', '')

    def upload(self, sources, remote_dir, timeout):
        self.calls.append(('upload', sources, remote_dir, timeout))

    def download(self, remote_path, local_dir, timeout):
        if remote_path.endswith('/final'):
            final = local_dir / 'final'
            final.mkdir(parents=True)
            save_file({'lora_A.weight': __import__('numpy').zeros((1, 1), dtype='float32')}, final / 'epoch-0.safetensors')
        else:
            (local_dir / 'cloud-training.log').write_text('ok')


@pytest.fixture
def cloud_settings(tmp_path, monkeypatch):
    key = tmp_path / 'id_ed25519'
    key.write_text('fixture')
    monkeypatch.setattr(settings, 'xiangong_api_token', type(settings.xiangong_api_token)('token'))
    monkeypatch.setattr(settings, 'xiangong_instance_id', 'instance-123')
    monkeypatch.setattr(settings, 'xiangong_ssh_key_path', key)
    monkeypatch.setattr(settings, 'xiangong_project_root', '/root/xiangong_video_lora_v1')
    monkeypatch.setattr(settings, 'cloud_auto_release_gpu', True)
    return tmp_path


def _request(root: Path) -> TrainRequest:
    job = root / 'job-123'
    (job / 'training').mkdir(parents=True)
    metadata = job / 'metadata.csv'
    metadata.write_text('image,caption,prompt\n')
    return TrainRequest(job, metadata, 'demo_style', 'demo')


def _fake_release(path: Path) -> None:
    path.write_bytes(b'zip fixture')


def test_cloud_trainer_boots_downloads_and_releases_gpu(cloud_settings):
    client = FakeClient()
    trainer = XiangongCloudTrainer(lambda: client, FakeExecutor, _fake_release)
    result = trainer.train(_request(cloud_settings))

    assert result.backend == 'xiangong'
    assert result.output_path.is_file()
    assert ('boot', 'instance-123') in client.calls
    assert ('release', 'instance-123') in client.calls
    assert client.calls[-1] == ('close',)


def test_cloud_trainer_releases_gpu_after_training_failure(cloud_settings):
    client = FakeClient()
    executor = FakeExecutor
    executor.fail_training = True
    try:
        with pytest.raises(RuntimeError, match='remote failed'):
            XiangongCloudTrainer(lambda: client, executor, _fake_release).train(_request(cloud_settings))
    finally:
        executor.fail_training = False

    assert ('release', 'instance-123') in client.calls
    assert any(event['event'] == 'training_failed' for event in __import__('json').loads(
        (cloud_settings / 'job-123/cloud-lifecycle.json').read_text()))


def test_cloud_trainer_does_not_report_release_or_99_when_boot_has_no_gpu(cloud_settings):
    client = FakeClient()
    client.fail_boot = True
    progress = []
    request = _request(cloud_settings)
    request.progress = lambda stage, percent, message: progress.append((stage, percent, message))

    with pytest.raises(XiangongAPIError, match='可用GPU不足'):
        XiangongCloudTrainer(lambda: client, FakeExecutor, _fake_release).train(request)

    assert ('release', 'instance-123') not in client.calls
    assert progress[-1][0] == '启动云 GPU'
    assert progress[-1][1] == 76


def test_cloud_status_lists_missing_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'xiangong_api_token', SecretStr(''))
    monkeypatch.setattr(settings, 'xiangong_instance_id', '')
    monkeypatch.setattr(settings, 'xiangong_ssh_key_path', tmp_path / 'missing-key')
    with TestClient(app) as client:
        payload = client.get('/api/cloud/status').json()
    assert payload['configured'] is False
    assert set(payload['missing']) == {
        'XIANGONG_API_TOKEN', 'XIANGONG_INSTANCE_ID', 'XIANGONG_SSH_KEY_PATH'
    }


def test_cloud_training_refuses_template_captions(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    store.save(Job(id='template-job', mode='style', name='demo', video_filename='input.mp4',
                   status='dryrun_done', stats={'caption_backend': 'template', 'selected_frames': 20}))
    with TestClient(app) as client:
        response = client.post('/api/jobs/template-job/cloud-train')
    assert response.status_code == 409
    assert '模板 Caption' in response.json()['detail']


def test_cloud_training_refuses_too_few_images(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    store.save(Job(id='small-job', mode='style', name='demo', video_filename='input.mp4',
                   status='dryrun_done', stats={'caption_backend': 'deepseek', 'selected_frames': 4}))
    with TestClient(app) as client:
        response = client.post('/api/jobs/small-job/cloud-train')
    assert response.status_code == 409
    assert '至少需要' in response.json()['detail']


def test_cloud_training_allows_retry_after_cloud_resource_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    key = tmp_path / 'id_ed25519'
    key.write_text('fixture')
    monkeypatch.setattr(settings, 'xiangong_api_token', SecretStr('token'))
    monkeypatch.setattr(settings, 'xiangong_instance_id', 'instance-123')
    monkeypatch.setattr(settings, 'xiangong_ssh_key_path', key)
    job_dir = settings.data_root / 'retry-job'
    job_dir.mkdir(parents=True)
    (job_dir / 'cloud-lifecycle.json').write_text('[]')
    store.save(Job(id='retry-job', mode='style', name='demo', video_filename='input.mp4',
                   status='failed', message='可用GPU不足，请稍后重新尝试',
                   stats={'caption_backend': 'deepseek', 'selected_frames': 20}))

    async def fake_cloud_training(_job_id):
        return None

    monkeypatch.setattr('app.main.execute_cloud_training', fake_cloud_training)
    with TestClient(app) as client:
        response = client.post('/api/jobs/retry-job/cloud-train')
    assert response.status_code == 200
    assert store.get('retry-job').status == 'queued_training'
