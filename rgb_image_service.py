from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class RgbImageService:
    @staticmethod
    def load_rgb_array(image_path: Path) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        return np.asarray(image, dtype=np.uint8)
