import pickle

import numpy as np
import pytest

from augmend import Augmend, ColorJitter, Gamma, Identity, IntensityClip, IntensityScaleShift, Quantize


@pytest.mark.parametrize("shape", [(16, 32), (8, 16, 32)])
def test_gamma_channels(shape):
    spatial = tuple(range(len(shape)))
    gray = np.full(shape, 0.4, np.float32)
    gamma = Gamma(axis=spatial)
    y = gamma(gray, rng=np.random.RandomState(1))
    assert np.ptp(y) == 0
    assert np.array_equal(y, gamma(gray[..., None], rng=np.random.RandomState(1))[..., 0])
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    assert np.ptp(Gamma()(rgb)) == 0
    channels = gamma(rgb, rng=np.random.RandomState(1)).reshape(-1, 3)
    assert np.all(np.ptp(channels, axis=0) == 0) and np.ptp(channels[0]) > 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_intensities(dtype):
    x = np.array([-0.5, 0, 0.25, 0.75, 1, 1.5], dtype=dtype)
    with np.errstate(invalid="raise"):
        np.testing.assert_allclose(Gamma(0.5)(x), [-0.5, 0, 0.5, np.sqrt(0.75), 1, np.sqrt(1.5)])
    np.testing.assert_allclose(IntensityClip(0.5)(x), [-1, 0, 0.5, 1, 1, 1])
    np.testing.assert_allclose(Quantize(4)(x), [-2/3, 0, 1/3, 2/3, 1, 4/3])
    np.testing.assert_array_equal(x, [-0.5, 0, 0.25, 0.75, 1, 1.5])
    for op in (Gamma(), IntensityClip(), Quantize()):
        y = op(x, rng=np.random.default_rng(42))
        assert y.dtype == dtype and y.shape == x.shape
        assert np.array_equal(y, pickle.loads(pickle.dumps(op))(x, rng=np.random.default_rng(42)))
        with pytest.raises(ValueError, match="floating-point"):
            op(np.zeros(4, np.uint8))


def test_quantize_grid():
    x = np.linspace(0, 1, 1024, dtype=np.float32)
    rng = np.random.RandomState(0)
    for _ in range(50):
        y = np.unique(Quantize()(x, rng=rng))
        assert 16 <= len(y) <= 64
        np.testing.assert_allclose(y, np.linspace(0, 1, len(y)), rtol=1e-6)
        assert y[0] == 0 and y[-1] == 1


@pytest.mark.parametrize("op,value", [(Gamma, 0), (Gamma, (2, 1)), (IntensityClip, (-1, 1)),
                                       (IntensityClip, np.inf), (Quantize, 1), (Quantize, (2, 8.5))])
def test_invalid_intensity_ranges(op, value):
    with pytest.raises(ValueError):
        op(value)


def test_invert_keeps_background():
    x = np.ones((16, 16), np.float32)
    x[4:8] = 0.2
    y = IntensityScaleShift(scale=(0.5, 2), shift=(0, 0), invert=True)(x, rng=np.random.RandomState(0))
    assert np.allclose(y[x == 1], 1)
    assert not np.allclose(y[4:8], 0.2)


@pytest.mark.parametrize("seed", range(3))
def test_invert_equals_transform_of_inverse(seed):
    x = np.random.RandomState(seed).rand(16, 16, 3).astype(np.float32)
    kwargs = dict(scale=(0.8, 1.2), shift=(-0.1, 0.1), axis=(0, 1))
    y = IntensityScaleShift(invert=True, **kwargs)(x, rng=np.random.RandomState(seed))
    y_ref = 1 - IntensityScaleShift(**kwargs)(1 - x, rng=np.random.RandomState(seed))
    assert np.allclose(y, y_ref)


def test_scale_is_log_uniform():
    x = np.ones((4000, 1), np.float32)
    s = IntensityScaleShift(scale=(0.25, 4), shift=(0, 0), axis=1)(x, rng=np.random.RandomState(0))[:, 0]
    assert s.min() >= 0.25 and s.max() <= 4
    assert abs(np.median(np.log(s))) < 0.1  # a factor and its inverse are equally likely
    assert abs(np.mean(s < 0.5) - 0.25) < 0.03 and abs(np.mean(s > 2) - 0.25) < 0.03
    with pytest.raises(ValueError):
        IntensityScaleShift(scale=(0, 2))(x)


def test_invert_rejects_integer_images():
    with pytest.raises(ValueError):
        IntensityScaleShift(invert=True)(np.zeros((8, 8), np.uint8))


def _rgb(seed=0):
    x = np.random.RandomState(seed).rand(32, 40, 3).astype(np.float32)
    x[:4] = 0.5  # gray
    x[4:6] = 0  # black
    return x


def test_color_jitter_matches_torchvision():
    torch = pytest.importorskip("torch")
    F = pytest.importorskip("torchvision.transforms.functional")
    from augmend.transforms.intensity import color_jitter

    x = _rgb()
    rng = np.random.RandomState(0)
    for _ in range(20):
        fb, fc, fs, fh = rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5), rng.uniform(0, 2), rng.uniform(-0.5, 0.5)
        t = torch.from_numpy(np.moveaxis(x, -1, 0).copy())
        t = F.adjust_hue(F.adjust_saturation(F.adjust_contrast(F.adjust_brightness(t, fb), fc), fs), fh)
        y = color_jitter(x, None, (fb, fb), (fc, fc), (fs, fs), (fh, fh))
        assert np.allclose(y, np.moveaxis(t.numpy(), 0, -1), atol=1e-5)


def test_color_jitter_identity():
    x = _rgb()
    y = ColorJitter(brightness=0, contrast=0, saturation=0, hue=0)(x, rng=np.random.RandomState(0))
    assert np.allclose(x, y, atol=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_color_jitter_hue_saturation_keep_gray(seed):
    x = np.repeat(np.random.RandomState(seed).rand(16, 16, 1), 3, axis=-1).astype(np.float32)
    y = ColorJitter(brightness=0, contrast=0, saturation=0.5, hue=0.5)(x, rng=np.random.RandomState(seed))
    # grayscale weights (as in torchvision) sum to 0.9999
    assert np.allclose(x, y, atol=1e-4)


@pytest.mark.parametrize("dtype", (np.uint8, np.float32, np.float64))
def test_color_jitter_dtype(dtype):
    x = _rgb()
    x = (255 * x).astype(np.uint8) if dtype == np.uint8 else x.astype(dtype)
    y = ColorJitter()(x, rng=np.random.RandomState(0))
    assert y.dtype == x.dtype and y.shape == x.shape
    a = ColorJitter()(x, rng=np.random.RandomState(1))
    b = ColorJitter()(x, rng=np.random.RandomState(1))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("x", (np.zeros((8, 8, 4), np.float32), np.zeros((8, 8, 3), np.uint16)))
def test_color_jitter_invalid_input(x):
    with pytest.raises(ValueError):
        ColorJitter()(x)


@pytest.mark.parametrize("kwargs", (dict(brightness=-0.1), dict(hue=0.6), dict(contrast=(1.2, 0.8))))
def test_color_jitter_invalid_params(kwargs):
    with pytest.raises(ValueError):
        ColorJitter(**kwargs)


def test_color_jitter_pipeline_with_labels():
    x = _rgb()
    lbl = (x[..., 0] > 0.5).astype(np.uint16)
    aug = Augmend()
    aug.add([ColorJitter(hue=0.1), Identity()])
    aug2 = pickle.loads(pickle.dumps(aug))
    x1, l1 = aug([x, lbl], rng=np.random.RandomState(0))
    x2, _ = aug2([x, lbl], rng=np.random.RandomState(0))
    assert np.array_equal(l1, lbl) and np.array_equal(x1, x2) and not np.allclose(x1, x)
