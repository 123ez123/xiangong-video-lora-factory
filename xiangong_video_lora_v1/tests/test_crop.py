import json
import csv

import cv2
import numpy as np

from app.pipeline.crop import apply_crop_manifest, crop_image, suggest_crop


def test_fixed_ratio_crop_outputs_exact_training_size(tmp_path):
    source = tmp_path / 'wide.jpg'
    image = np.zeros((600, 1200, 3), dtype=np.uint8)
    image[:, 850:1150] = (0, 0, 255)
    cv2.imencode('.jpg', image)[1].tofile(source)

    output = tmp_path / 'training' / 'frame.jpg'
    record = crop_image(source, output, 1024, 1024)
    result = cv2.imdecode(np.fromfile(output, dtype=np.uint8), cv2.IMREAD_COLOR)

    assert result.shape[:2] == (1024, 1024)
    assert record.width == record.height == 600
    assert record.x > 300


def test_crop_manifest_is_written_by_dataset(tmp_path, monkeypatch):
    from app.config import settings
    from app.pipeline.dataset import build_dataset
    from app.pipeline.quality import FrameQuality

    monkeypatch.setattr(settings, 'crop_width', 768)
    monkeypatch.setattr(settings, 'crop_height', 1024)
    source = tmp_path / 'source.jpg'
    cv2.imencode('.jpg', np.full((900, 1600, 3), 127, dtype=np.uint8))[1].tofile(source)
    quality = FrameQuality(source, 100, 0, 1)
    build_dataset([quality], tmp_path, 'style', 'demo')

    manifest = json.loads((tmp_path / 'crops.json').read_text(encoding='utf8'))
    result = cv2.imdecode(np.fromfile(tmp_path / 'training/frame_0001.jpg', dtype=np.uint8), cv2.IMREAD_COLOR)
    assert manifest['target_width'] == 768
    assert manifest['target_height'] == 1024
    assert result.shape[:2] == (1024, 768)


def test_invalid_crop_size_is_rejected():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    try:
        suggest_crop(image, 0, 1024)
    except ValueError as exc:
        assert '大于 0' in str(exc)
    else:
        raise AssertionError('invalid dimensions must fail')


def test_reviewed_crop_rewrites_training_image_and_manifest(tmp_path, monkeypatch):
    from app.config import settings
    from app.pipeline.dataset import build_dataset
    from app.pipeline.quality import FrameQuality

    monkeypatch.setattr(settings, 'crop_width', 256)
    monkeypatch.setattr(settings, 'crop_height', 256)
    source = tmp_path / 'source.jpg'
    image = np.zeros((400, 800, 3), dtype=np.uint8)
    image[:, 400:] = (0, 255, 0)
    cv2.imencode('.jpg', image)[1].tofile(source)
    build_dataset([FrameQuality(source, 100, 0, 1)], tmp_path, 'style', 'demo')

    manifest = json.loads((tmp_path / 'crops.json').read_text(encoding='utf8'))
    frame = manifest['images'][0]
    apply_crop_manifest(tmp_path, [{
        'output': frame['output'], 'x': 400, 'y': 0, 'width': 400, 'height': 400,
    }])

    changed = cv2.imdecode(np.fromfile(tmp_path / frame['output'], dtype=np.uint8), cv2.IMREAD_COLOR)
    saved = json.loads((tmp_path / 'crops.json').read_text(encoding='utf8'))
    assert float(changed[:, :, 1].mean()) > 240
    assert saved['strategy'] == 'review-confirmed-v1'
    assert saved['images'][0]['x'] == 400


def test_review_requires_every_image(tmp_path):
    (tmp_path / 'crops.json').write_text(json.dumps({
        'target_width': 1024, 'target_height': 1024,
        'images': [{'source': 'crop_sources/a.jpg', 'output': 'training/a.jpg'}],
    }), encoding='utf8')
    try:
        apply_crop_manifest(tmp_path, [])
    except ValueError as exc:
        assert '全部裁切图片' in str(exc)
    else:
        raise AssertionError('partial review must fail')


def test_review_can_remove_a_bad_training_frame(tmp_path, monkeypatch):
    from app.config import settings
    from app.pipeline.dataset import build_dataset
    from app.pipeline.quality import FrameQuality

    monkeypatch.setattr(settings, 'crop_width', 256)
    monkeypatch.setattr(settings, 'crop_height', 256)
    sources = []
    for index, value in enumerate((60, 180), 1):
        source = tmp_path / f'source-{index}.jpg'
        cv2.imencode('.jpg', np.full((300, 400, 3), value, dtype=np.uint8))[1].tofile(source)
        sources.append(FrameQuality(source, 100, 0, 0 if index == 1 else ((1 << 64) - 1)))
    build_dataset(sources, tmp_path, 'style', 'demo')
    manifest = json.loads((tmp_path / 'crops.json').read_text(encoding='utf8'))
    removed = manifest['images'][0]
    kept = manifest['images'][1]

    apply_crop_manifest(tmp_path, [{
        'output': kept['output'], 'x': kept['x'], 'y': kept['y'],
        'width': kept['width'], 'height': kept['height'],
    }], deleted=[removed['output']])

    saved = json.loads((tmp_path / 'crops.json').read_text(encoding='utf8'))
    rows = list(csv.DictReader((tmp_path / 'metadata.csv').open(encoding='utf8')))
    assert [item['output'] for item in saved['images']] == [kept['output']]
    assert [row['image'] for row in rows] == [kept['output']]
    assert not (tmp_path / removed['output']).exists()
    assert (tmp_path / 'rejected_manual' / removed['output']).is_file()


def test_review_cannot_remove_every_training_frame(tmp_path):
    (tmp_path / 'crops.json').write_text(json.dumps({
        'target_width': 1024, 'target_height': 1024,
        'images': [{'source': 'crop_sources/a.jpg', 'output': 'training/a.jpg'}],
    }), encoding='utf8')
    try:
        apply_crop_manifest(tmp_path, [], deleted=['training/a.jpg'])
    except ValueError as exc:
        assert '至少保留一张' in str(exc)
    else:
        raise AssertionError('removing every frame must fail')
