import cv2
import numpy as np

from aquavision.enhance import clahe
from aquavision.quality import uciqe


def scene(contrast):
    noise = np.random.default_rng(0).normal(0, contrast, (90, 160, 3))
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 3) * 8 + (110, 130, 90), 0, 255).astype(np.uint8)


def test_flat_gray_has_no_quality():
    assert uciqe(np.full((20, 20, 3), 128, np.uint8)) < 0.01


def test_contrast_raises_the_score():
    flat, rich = scene(3), scene(12)
    assert uciqe(rich) > uciqe(flat)
    assert uciqe(clahe(flat)) > uciqe(flat)
