import csv
import json

import cv2
import numpy as np
import pytest
import httpx

from app.pipeline.caption import (
    annotate_caption_quality, apply_caption_review, caption_dataset, caption_quality,
    clean_caption, create_captioner, is_text_heavy_answer,
)


class FakeCaptioner:
    name = 'fake-vision'
    model_id = 'fake-vision@1'

    def __init__(self):
        self.calls = 0
        self.closed = False

    def caption(self, image, mode):
        self.calls += 1
        return ('a wide animated landscape with two travellers crossing a stone bridge, '
                'soft evening light, layered mountains, blue shadows, and detailed wooden textures')

    def close(self):
        self.closed = True


class ShortThenValidCaptioner(FakeCaptioner):
    def caption(self, image, mode):
        self.calls += 1
        if self.calls == 1:
            return 'Colorful animated scene'
        return super().caption(image, mode)


def make_dataset(tmp_path):
    training = tmp_path / 'training'
    training.mkdir()
    image = training / 'frame_0001.jpg'
    cv2.imencode('.jpg', np.full((64, 64, 3), 100, dtype=np.uint8))[1].tofile(image)
    metadata = tmp_path / 'metadata.csv'
    metadata.write_text('image,caption,prompt\ntraining/frame_0001.jpg,old,old\n', encoding='utf8')
    return metadata


def test_caption_dataset_rewrites_metadata_and_uses_cache(tmp_path):
    metadata = make_dataset(tmp_path)
    first = FakeCaptioner()
    result = caption_dataset(metadata, tmp_path, 'style', 'vlf_demo', first)
    assert result.generated == 1
    assert first.calls == 1 and first.closed
    row = next(csv.DictReader(metadata.open(encoding='utf8')))
    assert row['caption'].startswith('vlf_demo, a wide animated landscape')
    assert row['prompt'] == row['caption']

    second = FakeCaptioner()
    cached = caption_dataset(metadata, tmp_path, 'style', 'vlf_demo', second)
    assert cached.cache_hits == 1
    assert second.calls == 0 and second.closed
    assert json.loads((tmp_path / 'captions.json').read_text(encoding='utf8'))['model_id'] == 'fake-vision@1'


def test_caption_dataset_retries_an_invalid_short_model_answer(tmp_path):
    metadata = make_dataset(tmp_path)
    engine = ShortThenValidCaptioner()

    result = caption_dataset(metadata, tmp_path, 'style', 'vlf_demo', engine)

    assert result.generated == 1
    assert engine.calls == 3
    assert next(csv.DictReader(metadata.open(encoding='utf8')))['caption'].startswith('vlf_demo,')


def test_caption_review_updates_metadata_and_evidence(tmp_path):
    metadata = make_dataset(tmp_path)
    caption_dataset(metadata, tmp_path, 'style', 'vlf_demo', FakeCaptioner())
    edited = ('vlf_demo, a distant traveller crosses an old bridge beneath misty mountains, '
              'with cool dawn lighting, broad composition, muted blue colours, and rough stone textures')
    apply_caption_review(metadata, tmp_path, [{
        'image': 'training/frame_0001.jpg', 'caption': edited,
    }], 'vlf_demo')
    row = next(csv.DictReader(metadata.open(encoding='utf8')))
    evidence = json.loads((tmp_path / 'captions.json').read_text(encoding='utf8'))
    assert row['caption'] == edited
    assert row['prompt'] == edited
    assert evidence['review_status'] == 'confirmed'
    assert evidence['images'][0]['reviewed'] is True


def test_caption_review_rejects_partial_submission(tmp_path):
    metadata = make_dataset(tmp_path)
    caption_dataset(metadata, tmp_path, 'style', 'vlf_demo', FakeCaptioner())
    with pytest.raises(ValueError, match='全部图片'):
        apply_caption_review(metadata, tmp_path, [], 'vlf_demo')


def test_caption_quality_scores_complete_visual_description():
    score, issues = caption_quality(
        'vlf_demo, a wide shot shows a traveller crossing a stone bridge in a layered mountain landscape, '
        'with cool blue colors, soft evening lighting, long shadows, and rough wooden textures'
    )
    assert score >= 85
    assert not issues


def test_caption_quality_flags_near_duplicate_descriptions():
    caption = ('vlf_demo, a wide shot shows a traveller crossing a stone bridge under soft evening light, '
               'with cool blue colors, layered mountain scenery, and rough wooden textures')
    annotated, flagged = annotate_caption_quality([
        {'image': 'a.jpg', 'caption': caption},
        {'image': 'b.jpg', 'caption': caption + ' nearby'},
    ])
    assert flagged >= 1
    assert any('过于相似' in issue for issue in annotated[1]['quality_issues'])


def test_visual_model_text_heavy_decision_is_recognized():
    assert is_text_heavy_answer('REJECT_TEXT_HEAVY')
    assert is_text_heavy_answer('A split screen displaying end credits in white text')


@pytest.mark.parametrize('text', [
    'This image shows a hero standing in a field with dramatic lighting and mountains in the distance',
    'too short to become useful training data',
    'A subtitle appears below the detailed character while they walk through an illuminated city street at night',
])
def test_low_quality_or_meta_caption_is_rejected(text):
    with pytest.raises(ValueError):
        clean_caption(text, 'vlf_demo')


def test_deepseek_backend_requires_secret(monkeypatch):
    from app.config import settings
    from pydantic import SecretStr

    monkeypatch.setattr(settings, 'deepseek_api_key', SecretStr(''))
    with pytest.raises(RuntimeError, match='DEEPSEEK_API_KEY'):
        create_captioner('deepseek')


def test_deepseek_vision_request_uses_inline_image_and_official_alias(tmp_path, monkeypatch):
    from app.config import settings
    from app.pipeline.caption import DeepSeekCaptioner
    from pydantic import SecretStr

    seen = {}
    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={'choices': [{'message': {'content': (
            'a lone traveller crosses a broad stone bridge beneath layered mountains, '
            'with soft evening light, blue shadows, balanced composition, and weathered wooden details'
        )}}]})

    monkeypatch.setattr(settings, 'deepseek_api_key', SecretStr('test-secret'))
    image = tmp_path / 'frame.jpg'
    cv2.imencode('.jpg', np.full((64, 64, 3), 100, dtype=np.uint8))[1].tofile(image)
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url='https://api.deepseek.com')
    engine = DeepSeekCaptioner(client)
    result = engine.caption(image, 'style')
    engine.close()

    assert seen['model'] == 'deepseek-flash'
    assert seen['max_tokens'] >= 2048
    block = seen['messages'][0]['content'][1]['image_url']
    assert block['url'].startswith('data:image/jpeg;base64,')
    assert block['detail'] == 'original'
    assert 'stone bridge' in result
