"""Image quality without a reference picture."""

import cv2
import numpy as np


def uciqe(image: np.ndarray) -> float:
    """Underwater colour image quality (Yang and Sowmya, 2015); higher looks better to people.

    A weighted sum of the spread of the chroma, the contrast of the lightness and the mean
    saturation, all in CIELab. Implementations scale the channels differently, so values should
    only be compared with values of the same function.
    """
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lightness = lab[:, 0] / 100
    chroma = np.hypot(lab[:, 1], lab[:, 2]) / 100
    low, high = np.percentile(lightness, (1, 99))
    saturation = chroma / np.maximum(np.hypot(chroma, lightness), 1e-6)
    return float(0.4680 * chroma.std() + 0.2745 * (high - low) + 0.2576 * saturation.mean())
