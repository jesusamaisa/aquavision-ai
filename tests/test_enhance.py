import numpy as np
import pytest

from aquavision.enhance import CLASSICAL, ENHANCERS, get_enhancer, gray_world, white_balance


@pytest.fixture
def murky():
    """A low-contrast scene with the green-blue cast of deep water."""
    rng = np.random.default_rng(0)
    base = rng.normal(0, 8, (120, 200, 1)) + np.array([110.0, 120.0, 30.0])
    return np.clip(base, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", CLASSICAL)
@pytest.mark.parametrize("fill", [None, 0, 255])
def test_shape_and_type_survive_even_on_blank_images(murky, name, fill):
    image = murky if fill is None else np.full((64, 90, 3), fill, np.uint8)
    before = image.copy()
    result = ENHANCERS[name](image)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.array_equal(image, before), "the input image must not be modified"


@pytest.mark.parametrize("method", [gray_world, white_balance])
def test_colour_cast_shrinks(murky, method):
    def cast(image):
        # The corrections multiply channels, so the cast is a ratio, not a difference.
        means = image.reshape(-1, 3).mean(axis=0)
        return means.max() / means.min() - 1

    assert cast(method(murky)) < cast(murky) / 2


@pytest.mark.parametrize("name", ["clahe", "retinex"])
def test_contrast_rises(murky, name):
    assert ENHANCERS[name](murky).std(axis=(0, 1)).mean() > murky.std(axis=(0, 1)).mean()


def test_gamma_brightens_dark_and_darkens_bright():
    dark, bright = np.full((40, 40, 3), 40, np.uint8), np.full((40, 40, 3), 220, np.uint8)
    assert ENHANCERS["gamma"](dark).mean() > 40
    assert ENHANCERS["gamma"](bright).mean() < 220


def test_unknown_name_lists_choices():
    with pytest.raises(ValueError, match="clahe"):
        get_enhancer("magic")
