# Augme*nd*

Augmentation library for microscopy image analysis:

* simple augmentation pipeline for 2D and 3D numpy arrays
* consistent transforms of image/label pairs
* works with any data loader (e.g. a PyTorch `Dataset`)
* optional GPU acceleration via OpenCL

*The project is experimental and the API may change.*

![](imgs/augmerino.png)

See [Available augmentations](#available-augmentations) for all transforms.

## Installation

Requires Python >= 3.10.

```bash
pip install augmend
pip install "augmend[gpu]"  # GPU support via gputools
pip install git+https://github.com/stardist/augmend.git  # from source
```

## Usage

### Basic augmentation pipeline (single images)

Create a pipeline, add transforms (each applied with the given `probability`, default 1), and call it on an image:

```python
import numpy as np
from augmend import Augmend, AdditiveNoise, Elastic, FlipRot90

aug = Augmend()
aug.add(FlipRot90(axis=(0, 1)))
aug.add(Elastic(axis=(0, 1)))
aug.add(AdditiveNoise(sigma=0.3), probability=0.5)

img = np.zeros((128, 128), np.float32)
img[::16] = 1
result = aug(img)
```
![alt text](imgs/example2d.png)

### Transforming several images together

To transform several images the same way (e.g. image/label pairs), add a list of transforms, one per image. They are applied with the same random seed:

```python
aug.add([FlipRot90(), FlipRot90()])
X2, Y2 = aug([X, Y])
```

### Random number generators

By default, numpy's global random state is used, so `np.random.seed(...)` makes results reproducible. Alternatively, pass a `np.random.RandomState` or `np.random.Generator` to the pipeline (`Augmend(rng=...)`) or to a single call (`aug(x, rng=...)`). With `DataLoader` workers, do not pass a fixed `rng` to the pipeline: every worker gets a copy and produces the same augmentations (see [Usage with PyTorch](#usage-with-pytorch)).

### Augmenting in 3D

Almost all transforms accept nD arrays, with the transformed axes set by `axis`:

```python
import numpy as np
from augmend import Augmend, Elastic, FlipRot90

aug = Augmend()
aug.add([FlipRot90(axis=(0, 1, 2)),
         FlipRot90(axis=(0, 1, 2))],
        probability=0.9)

aug.add([Elastic(axis=(0, 1, 2), amount=5, order=1),
         Elastic(axis=(0, 1, 2), amount=5, order=0)],
        probability=0.9)

# example 3d image and label
x = np.zeros((100,) * 3, np.float32)
x[-20:, :20, :20] = 1.
x[30:40, -10:] = .8
Xs = np.meshgrid(*((np.arange(0, 100),) * 3), indexing="ij")
R = np.sqrt(np.sum([(X - c) ** 2 for X, c in zip(Xs, (70, 60, 50))], axis=0))
x[R < 20] = 1.4
y = np.zeros((100,) * 3, np.uint16)
y[R < 20] = 200

res = aug([x, y])
```

Original and 4 augmented volumes (top: image `x`, bottom: labels `y`):

![alt text](imgs/example3d.png)


### Usage with a data generator

`Augmend.flow` augments every item of an iterable, e.g. a generator of `(x_batch, y_batch)` pairs:

```python
aug = Augmend()
aug.add([FlipRot90(axis=(1, 2)), FlipRot90(axis=(1, 2))])

x_aug, y_aug = next(aug.flow(data_gen()))
```

### Usage with PyTorch

Call the pipeline inside `Dataset.__getitem__`. Drawing the seed from torch gives each `DataLoader` worker and epoch different augmentations, and `torch.manual_seed` makes them reproducible:

```python
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from augmend import Augmend, Elastic, FlipRot90

aug = Augmend()
aug.add([FlipRot90(axis=(0, 1)), FlipRot90(axis=(0, 1))])
aug.add([Elastic(axis=(0, 1), amount=5, order=1),
         Elastic(axis=(0, 1), amount=5, order=0)])


class AugmentedDataset(Dataset):
    def __init__(self, x, y, aug):
        self.x, self.y, self.aug = x, y, aug

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        rng = np.random.RandomState(torch.randint(0, 2**32, ()).item())
        x, y = self.aug([self.x[i], self.y[i]], rng=rng)
        # flips return views with negative strides, which torch.from_numpy rejects
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


loader = DataLoader(AugmentedDataset(x, y, aug), batch_size=4, num_workers=4)
```

For `tf.data` pipelines, wrap the pipeline with `tf.numpy_function`.

### RGB and histology (H&E) images

For normalized float images, `Gamma(gamma=(0.67, 1.5))` draws a log-uniform exponent for positive values.
All pixels share the exponent by default. Use `axis=(0, 1)` on YXC images to draw one per channel.
`IntensityClip(level=(0.7, 1))` clips at a uniform threshold and divides by it.
`Quantize(levels=(16, 64))` samples a log-uniform integer number of levels between zero and one
and rounds values outside that interval on the same grid. Each transform also accepts a fixed scalar.

`ColorJitter`, `HEStaining` and `IntensityScaleShift(invert=True)` work on RGB images (channels last, `uint8` or float in [0, 1]). `HEStaining` returns tiles with too little tissue unchanged:

```python
from augmend import Augmend, ColorJitter, FlipRot90, HEStaining, Identity, IntensityScaleShift

aug = Augmend()
aug.add([FlipRot90(axis=(0, 1)), FlipRot90(axis=(0, 1))])
aug.add([HEStaining(amount_matrix=0.15, amount_stains=0.4), Identity()])
aug.add([IntensityScaleShift(scale=(0.8, 1.2), shift=(-0.1, 0.1), axis=(0, 1), invert=True), Identity()])
aug.add([ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02), Identity()])

img2, lbl2 = aug([img, lbl])  # img: float RGB in [0, 1] of shape (H, W, 3)
```

### Filling pixels outside the image

`Scale`, `IsotropicScale`, `Rotate`, `Shift` and `Elastic` take `mode` and `cval` (as in `scipy.ndimage`), e.g. to reflect the image and set labels of pixels to ignore to -1:

```python
from augmend import Augmend, Scale

aug = Augmend()
aug.add([Scale(axis=(0, 1), amount=(0.7, 1.3), order=1, mode="reflect"),
         Scale(axis=(0, 1), amount=(0.7, 1.3), order=0, mode="constant", cval=-1)])
```

### GPU

`Elastic`, `Scale`, `IsotropicScale`, `Shift` and `GaussianBlur` run on the GPU with `use_gpu=True`, which requires [`gputools`](https://github.com/maweigert/gputools) (`pip install "augmend[gpu]"`).

### Available augmentations

Each example shows one random output (`Identity()` shows the input), created with [`scripts/create_examples_readme.py`](scripts/create_examples_readme.py) from the example images in `augmend.data` (`test_image_nuclei_2d()` and `test_image_he_2d()`, as in `stardist.data`). Parameters not shown use their defaults.

| Transform | Description | Example |
| --- | --- | --- |
| `Identity()` | Input, unchanged | <img src="imgs/examples/identity.png" width="160"> |
| **Geometric** | | |
| `FlipRot90()` | Random flip and axis permutation (90 degree rotation) of the axes in `axis` | <img src="imgs/examples/fliprot90.png" width="160"> |
| `Flip()` | Random flip of the axes in `axis` | <img src="imgs/examples/flip.png" width="160"> |
| `Rotate()` | Rotation by a random angle (random rotation matrix in nD) | <img src="imgs/examples/rotate.png" width="160"> |
| `Scale(amount=(0.5, 2))` | Zoom by a random factor per axis, keeping the image shape; `isotropic=(low, high)` adds one factor shared by all axes (drawn with `isotropic_probability`), in the same interpolation | <img src="imgs/examples/scale.png" width="160"> |
| `IsotropicScale(amount=(0.5, 2))` | Zoom by the same random factor for all axes | <img src="imgs/examples/isotropic_scale.png" width="160"> |
| `Shift(amount=(-30, 30))` | Shift by a random number of pixels per axis | <img src="imgs/examples/shift.png" width="160"> |
| `Elastic(grid=5, amount=8)` | Random displacements (at most `amount` pixels) on a coarse grid of `grid` points per axis, interpolated to all pixels | <img src="imgs/examples/elastic.png" width="160"> |
| `RandomCrop(size=(96, 96))` | Crop of the given size at a random position | <img src="imgs/examples/random_crop.png" width="160"> |
| **Intensity** | | |
| `IntensityScaleShift(scale=(0.5, 2), shift=(-0.2, 0.2))` | `x * s + t` with random `s` and `t`; axes not in `axis` (e.g. channels) get independent values | <img src="imgs/examples/intensity_scale_shift.png" width="160"> |
| `AdditiveNoise(sigma=0.1)` | Additive Gaussian noise; `sigma` is the standard deviation or a range to draw it from | <img src="imgs/examples/additive_noise.png" width="160"> |
| `GaussianBlur(amount=(1, 4))` | Gaussian blur with a random sigma per axis | <img src="imgs/examples/gaussian_blur.png" width="160"> |
| **Masking** | | |
| `CutOut(width=(10, 30), n=(2, 6))` | Set a random number of boxes with random size to `val` | <img src="imgs/examples/cutout.png" width="160"> |
| `DropPlanes(n=3, width=6)` | Set `n` random planes (rows or columns in 2D) of thickness `width` along a random axis to `val` | <img src="imgs/examples/drop_planes.png" width="160"> |
| `DropEdgePlanes(width=30)` | Set the planes of thickness `width` at a random edge to `val` | <img src="imgs/examples/drop_edge_planes.png" width="160"> |
| **RGB (channels last, `uint8` or float in [0, 1])** | | |
| `Identity()` | Input, unchanged | <img src="imgs/examples/identity_rgb.png" width="160"> |
| `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)` | Random brightness, contrast, saturation and hue changes, as in torchvision's `ColorJitter` | <img src="imgs/examples/color_jitter.png" width="160"> |
| `HEStaining()` | Random perturbation of the estimated H&E stain vectors and stain amounts | <img src="imgs/examples/he_staining.png" width="160"> |
| `IntensityScaleShift(scale=(0.5, 1.5), shift=(-0.1, 0.1), axis=(0, 1), invert=True)` | Scale and shift `1 - x` per channel, so a bright background stays bright | <img src="imgs/examples/intensity_scale_shift_invert.png" width="160"> |

Transforms can be combined: `t1 + t2` applies both in sequence, `t1 | t2` one of them at random. `Identity()` leaves the input unchanged (e.g. labels under intensity transforms), and `Lambda(func)` wraps a function `func(x, rng)`. `Choice(t1, t2, weights=...)` is a pipeline that applies one of its transforms at random.

## Changelog

### 0.2.0

- New: `ColorJitter`, `HEStaining`, `IntensityScaleShift(invert=True)`, `Scale(isotropic=...)`, `cval` for geometric transforms, `rng` for `Choice`, example images in `augmend.data`
- `rng` can be a `np.random.Generator`; pipelines are picklable and work with `DataLoader` workers
- Faster `Elastic` and `GaussianBlur` (same output)
- Fixed: `DropPlanes` used `n` as plane thickness instead of `width`, `GaussianBlur` failed for scalar `amount`

Breaking:

- Requires Python >= 3.10
- Removed `tf_map`, `torch_wrap` and `augmend.torch_utils` (see [Usage with PyTorch](#usage-with-pytorch))
- `aug(x, rng=r)` no longer replaces the pipeline rng; use `Augmend(rng=r)`
- `Scale`, `IsotropicScale` and `IntensityScaleShift` draw scale factors log-uniformly and require `0 < low <= high`, so results differ from 0.1.x
