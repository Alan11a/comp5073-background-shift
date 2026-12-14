"""A background swap must leave the selected foreground pixels unchanged."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.infer import pixels


def test_paired_pixels(tmp_path):
    foreground = np.full((224, 224, 3), 200, dtype=np.uint8)
    first = np.full_like(foreground, 20)
    second = np.full_like(foreground, 80)
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[30:190, 40:180] = 1
    for name, value in (("fg.JPEG", foreground), ("a.JPEG", first), ("b.JPEG", second)):
        Image.fromarray(value).save(tmp_path / name, quality=100)
    np.save(tmp_path / "mask.npy", mask)
    outputs = []
    for donor in ("a.JPEG", "b.JPEG"):
        row = {"sample_id": donor, "image": "-", "fg": "fg.JPEG", "bg": donor, "mask": "mask.npy"}
        outputs.append(pixels(row, Path(tmp_path)))
    selected = mask.astype(bool)
    assert np.array_equal(outputs[0][selected], outputs[1][selected])
    assert not np.array_equal(outputs[0][~selected], outputs[1][~selected])
