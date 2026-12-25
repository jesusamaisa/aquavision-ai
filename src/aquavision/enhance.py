"""Classical underwater image enhancement methods.

Every method takes and returns an ``uint8`` BGR image of the same size, so any of them can be
placed in front of the detector without touching the rest of the pipeline.
"""

from collections.abc import Callable

import cv2
import numpy as np

Enhancer = Callable[[np.ndarray], np.ndarray]


def identity(image: np.ndarray) -> np.ndarray:
    """Return the image unchanged (the control condition)."""
    return image


def _scale_channels(image: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Multiply each channel by its gain through a lookup table."""
    ramp = np.arange(256, dtype=np.float32)[:, None] * gains.astype(np.float32)[None, :]
    table = np.clip(ramp + 0.5, 0, 255).astype(np.uint8)[None, :, :]
    return cv2.LUT(image, table)


def gray_world(image: np.ndarray, max_gain: float = 4.0) -> np.ndarray:
    """Remove the colour cast by assuming that the average scene colour is gray.

    ``max_gain`` stops an almost empty channel (red, deep under water) from being amplified
    into pure sensor noise.
    """
    means = np.array(cv2.mean(image)[:3])
    return _scale_channels(image, np.clip(means.mean() / np.maximum(means, 1e-3), 0, max_gain))


def white_balance(image: np.ndarray, percentile: float = 99.0, max_gain: float = 4.0) -> np.ndarray:
    """Stretch each channel so that its brightest pixels become white (white-patch rule)."""
    sample = image[::4, ::4].reshape(-1, 3)
    white = np.percentile(sample, percentile, axis=0)
    return _scale_channels(image, np.clip(255.0 / np.maximum(white, 1.0), 0, max_gain))


def clahe(image: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Raise local contrast on the lightness channel only, so colours are not shifted."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clip_limit, (tiles, tiles)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma(image: np.ndarray, target_mean: float = 0.45) -> np.ndarray:
    """Choose the gamma that moves the mean brightness to ``target_mean``."""
    mean = float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[::4, ::4])) / 255.0
    exponent = np.log(target_mean) / np.log(np.clip(mean, 0.02, 0.98))
    exponent = float(np.clip(exponent, 0.4, 2.5))
    table = ((np.arange(256) / 255.0) ** exponent * 255.0 + 0.5).astype(np.uint8)
    return cv2.LUT(image, table)


def retinex(image: np.ndarray, sigmas: tuple[float, ...] = (15, 80, 250)) -> np.ndarray:
    """Multi-scale Retinex: divide out a blurred estimate of the illumination.

    The illumination is smooth by definition, so it is estimated on a quarter-size image. This
    makes the large Gaussian blurs affordable and does not visibly change the result.
    """
    height, width = image.shape[:2]
    log_image = np.log1p(image.astype(np.float32))
    small = cv2.resize(
        image, (max(width // 4, 1), max(height // 4, 1)), interpolation=cv2.INTER_AREA
    )
    small = small.astype(np.float32)
    illumination = sum(np.log1p(cv2.GaussianBlur(small, (0, 0), s / 4)) for s in sigmas)
    illumination = cv2.resize(illumination / len(sigmas), (width, height))
    reflectance = log_image - illumination
    low, high = np.percentile(reflectance[::4, ::4].reshape(-1, 3), (1, 99), axis=0)
    stretched = (reflectance - low) / np.maximum(high - low, 1e-6)
    return np.clip(stretched * 255.0, 0, 255).astype(np.uint8)


ENHANCERS: dict[str, Enhancer] = {
    "none": identity,
    "gray_world": gray_world,
    "white_balance": white_balance,
    "clahe": clahe,
    "gamma": gamma,
    "retinex": retinex,
}


def get_enhancer(name: str) -> Enhancer:
    """Look up an enhancer by name and fail with the list of valid names."""
    try:
        return ENHANCERS[name]
    except KeyError:
        raise ValueError(f"unknown enhancer {name!r}; choose from {', '.join(ENHANCERS)}") from None
