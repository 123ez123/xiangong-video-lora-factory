from pathlib import Path

import cv2
import numpy as np

from app.pipeline.quality import FrameQuality
from app.pipeline.dataset import build_dataset
from app.pipeline.subtitle_repair import repair_subtitle_frame
from app.pipeline.subtitles import TextRegion


class BrightBottomDetector:
    name = 'fixture-detector'

    def detect(self, image_path: Path):
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image[70:].max() > 180:
            return [TextRegion([[30, 75], [170, 75], [170, 95], [30, 95]], 1.0)]
        return []


class MaskFillRepairer:
    name = 'fixture-repairer'

    def repair(self, image, mask):
        image[mask > 0] = 0
        return image


class WholeFrameRepairer:
    name = 'bad-fixture-repairer'

    def repair(self, image, mask):
        return np.full_like(image, 255)


def fixture(tmp_path):
    source_path = tmp_path / 'source.png'
    mask_path = tmp_path / 'source.subtitle-mask.png'
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[75:96, 30:171] = 255
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[70:99, 25:176] = 255
    cv2.imencode('.png', image)[1].tofile(source_path)
    cv2.imencode('.png', mask)[1].tofile(mask_path)
    return FrameQuality(source_path, 0.0, 1.0, 1, 'fixture-detector', mask_path.name)


def test_repair_accepts_clean_result_that_preserves_outside_mask(tmp_path):
    repaired, evidence = repair_subtitle_frame(
        fixture(tmp_path), tmp_path / 'repaired.png', MaskFillRepairer(), BrightBottomDetector()
    )
    assert repaired is not None
    assert evidence.accepted
    assert evidence.outside_mask_mae == 0
    assert repaired.subtitle_risk == 0


def test_repair_rejects_changes_outside_mask(tmp_path):
    repaired, evidence = repair_subtitle_frame(
        fixture(tmp_path), tmp_path / 'repaired.png', WholeFrameRepairer(), BrightBottomDetector()
    )
    assert repaired is None
    assert evidence.reason == 'outside_mask_changed'
    assert not (tmp_path / 'repaired.png').exists()


def test_failed_or_unavailable_repair_never_enters_training_dataset(tmp_path):
    quality = fixture(tmp_path)
    quality.subtitle_repair_status = 'failed'
    try:
        build_dataset([quality], tmp_path / 'job', 'style', 'demo')
    except ValueError as exc:
        assert '字幕修复未通过' in str(exc)
    else:
        raise AssertionError('failed repair must not enter the dataset')
