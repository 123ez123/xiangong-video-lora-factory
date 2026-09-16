import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import settings
from app.jobs import Job, store
from app.main import app, safe_trigger
from app.pipeline.caption import translate_caption_batch


def test_batch_translation_preserves_image_identity_and_adds_trigger(monkeypatch):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={
            'choices': [{'message': {'content': json.dumps({
                'translations': [{'id': 0, 'text': (
                    'a wide shot of three animated friends walking through a bright garden, '
                    'with soft sunlight, colorful flowers, balanced composition, and detailed stone paths'
                )}],
            })}}],
        })

    monkeypatch.setattr(settings, 'deepseek_api_key', SecretStr('test-secret'))
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url='https://api.deepseek.com')
    result = translate_caption_batch(
        [{'image': 'training/frame_0001.jpg', 'text': '三个朋友走在花园里'}],
        'zh_to_en', 'style', 'starcard_style', client,
    )
    client.close()

    assert result[0]['image'] == 'training/frame_0001.jpg'
    assert result[0]['text'].startswith('starcard_style,')
    assert 'Simplified Chinese' in seen['messages'][0]['content']


def test_translation_endpoint_persists_chinese_and_accepts_review_trigger(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'data_root', tmp_path / 'jobs')
    job = Job(
        id='bilingual', mode='style', name='demo', video_filename='input.mp4',
        trigger='old_trigger', status='caption_review',
    )
    store.save(job)
    evidence = {'images': [{'image': 'training/frame_0001.jpg', 'caption': 'old_trigger, a detailed garden scene'}]}
    (store.job_dir(job.id) / 'captions.json').write_text(json.dumps(evidence), encoding='utf8')

    def fake_translate(items, direction, mode, trigger):
        assert trigger == 'new_trigger'
        return [{'image': items[0]['image'], 'text': '明亮花园中的动画场景'}]

    monkeypatch.setattr('app.main.translate_caption_batch', fake_translate)
    with TestClient(app) as client:
        response = client.post(f'/api/jobs/{job.id}/captions/translate', json={
            'direction': 'en_to_zh',
            'trigger': 'new_trigger',
            'images': [{'image': 'training/frame_0001.jpg', 'text': 'a detailed garden scene'}],
        })

    saved = json.loads((store.job_dir(job.id) / 'captions.json').read_text(encoding='utf8'))
    assert response.status_code == 200
    assert saved['images'][0]['caption_zh'] == '明亮花园中的动画场景'


def test_trigger_validation_is_readable():
    assert safe_trigger('starcard_style', 'demo') == 'starcard_style'
    try:
        safe_trigger('中文 触发词', 'demo')
    except Exception as exc:
        assert getattr(exc, 'status_code', None) == 400
        assert '英文字母' in str(getattr(exc, 'detail', ''))
    else:
        raise AssertionError('invalid trigger should be rejected')
