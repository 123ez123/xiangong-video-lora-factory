"""Run against the actual Uvicorn service; saves verifiable artifacts."""
import csv
import io
import json
import os
import time
import zipfile
from pathlib import Path

import httpx


def main():
    evidence = Path('artifacts')
    with httpx.Client(base_url=os.getenv('VLF_BASE_URL', 'http://127.0.0.1:7860'), timeout=60) as client:
        assert client.get('/api/health').json()['trainer_backend'] == 'dryrun'
        for mode in ('auto', 'style', 'character'):
            with (evidence / 'smoke.mp4').open('rb') as f:
                response = client.post('/api/jobs', files={'video': ('smoke.mp4', f, 'video/mp4')},
                                       data={'mode': mode, 'project_name': 'smoke_' + mode})
            response.raise_for_status()
            job_id = response.json()['job_id']
            states = []
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                job = client.get('/api/jobs/' + job_id).json()
                states.append({'status': job['status'], 'progress': job['progress'], 'stage': job['stage']})
                if job['status'] == 'crop_review':
                    crops = client.get(f'/api/jobs/{job_id}/crops').json()
                    assert crops['images']
                    payload = {'images': [{k: image[k] for k in ('output', 'x', 'y', 'width', 'height')}
                                          for image in crops['images']]}
                    client.post(f'/api/jobs/{job_id}/crops', json=payload).raise_for_status()
                if job['status'] == 'caption_review':
                    captions = client.get(f'/api/jobs/{job_id}/captions').json()
                    payload = {'images': [{'image': item['image'], 'caption': item['caption']}
                                          for item in captions['images']]}
                    client.post(f'/api/jobs/{job_id}/captions', json=payload).raise_for_status()
                if job['status'] in {'dryrun_done', 'failed', 'review_required'}:
                    break
                time.sleep(.25)
            assert job['status'] == ('review_required' if mode == 'character' else 'dryrun_done'), job
            assert job['stats']['candidate_frames'] >= job['stats']['scenes'] * 3
            assert job['stats']['selected_frames'] > 0
            response = client.get(f'/api/jobs/{job_id}/download')
            response.raise_for_status()
            (evidence / f'{mode}-result.zip').write_bytes(response.content)
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                rows = list(csv.DictReader(io.StringIO(archive.read('metadata.csv').decode('utf8'))))
                assert len(rows) == job['stats']['selected_frames']
                for row in rows:
                    assert row['image'] in archive.namelist()
                    assert row['prompt'] == row['caption']
                assert 'selection.json' in archive.namelist()
                assert 'crops.json' in archive.namelist()
                if mode != 'character':
                    assert 'captions.json' in archive.namelist()
                    captions = json.loads(archive.read('captions.json'))
                    assert len(captions['images']) == len(rows)
                    assert job['stats']['caption_count'] == len(rows)
                assert 'config.json' in archive.namelist()
                assert not any(n.endswith('.safetensors') for n in archive.namelist())
            assert client.get(f'/api/jobs/{job_id}/lora').status_code == 409
            (evidence / f'{mode}-job.json').write_text(json.dumps({'job': job, 'states': states},
                ensure_ascii=False, indent=2), encoding='utf8')
            print(mode, job_id, job['status'], job['stats'])
        for content, status in [(b'', 400)]:
            assert client.post('/api/jobs', files={'video': ('empty.mp4', content)}).status_code == status


if __name__ == '__main__':
    main()
