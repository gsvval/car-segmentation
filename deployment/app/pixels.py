import numpy as np
from PIL import Image, ImageOps


def pixels(image, size=128):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(
        ((array - 0.5) / 0.5).transpose(2, 0, 1)
    )


def mask_pixels(mask, size=128):
    mask = mask.convert("L")
    mask = mask.resize((size, size), Image.Resampling.NEAREST)
    array = np.asarray(mask)
    return np.ascontiguousarray((array > 0).astype(np.int64))