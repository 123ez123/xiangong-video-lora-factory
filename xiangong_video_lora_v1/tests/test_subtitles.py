from pathlib import Path

import cv2
import numpy as np

from app.pipeline.quality import analyze
from app.pipeline.subtitles import TextRegion, analyze_text_regions, create_text_detector


class FakeTextDetector:
    name = 'fake-dbnet'

    def detect(self, image_path: Path) -> list[TextRegion]:
        return [TextRegion([[30, 78], [170, 78], [170, 96], [30, 96]], 0.95)]


def test_text_above_subtitle_band_is_ignored():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    detection = analyze_text_regions(
        image, [TextRegion([[20, 5], [180, 5], [180, 20], [20, 20]], 0.99)], 'fake'
    )
    assert detection.risk == 0
    assert not detection.mask.any()


def test_bottom_text_produces_dilated_mask_and_saved_evidence(tmp_path):
    path = tmp_path / 'frame.jpg'
    cv2.imencode('.jpg', np.zeros((100, 200, 3), dtype=np.uint8))[1].tofile(path)
    quality = analyze(path, FakeTextDetector())
    assert quality.subtitle_risk > 0.5
    assert quality.subtitle_detector == 'fake-dbnet'
    assert quality.subtitle_mask
    mask = cv2.imdecode(np.fromfile(tmp_path / quality.subtitle_mask, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert mask is not None and int(mask.sum()) > 0
    assert np.count_nonzero(mask) > 140 * 18


def test_unknown_detector_backend_is_rejected():
    try:
        create_text_detector('unknown')
    except ValueError as exc:
        assert '未知字幕检测后端' in str(exc)
    else:
        raise AssertionError('unknown backend should fail')
