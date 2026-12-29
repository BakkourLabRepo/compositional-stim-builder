# compositional-stim-builder

[![tests](https://github.com/BakkourLabRepo/compositional-stim-builder/actions/workflows/tests.yml/badge.svg)](https://github.com/BakkourLabRepo/compositional-stim-builder/actions/workflows/tests.yml)

Experiments on compositional learning and generalisation in cognitive science
and psychology often need stimuli built from interchangeable parts, covering
every combination. This package takes a folder of part images and a short
description of how the parts connect, and then builds every connected
combination.

<p align="center">
  <img src="examples/preview.gif" width="300" alt="Randomly sampled robot stimuli">
</p>

The repository includes 36 robot part images (6 categories, 6 images each):

<p align="center">
  <img src="examples/parts.png" width="560" alt="The 36 robot part images, one row per category">
</p>

From these, the default settings build all 14,466 connected robots with 1 to 5
parts:

<p align="center">
  <img src="examples/examples.png" alt="Example stimuli with 1 to 5 parts and their file names">
</p>

## Setup

Requires Python 3.10 or later.

```bash
git clone https://github.com/BakkourLabRepo/compositional-stim-builder.git
cd compositional-stim-builder
conda env create -f environment.yml
conda activate compositional-stim-builder
```

Or, without conda, run `pip install -e .` in a virtual environment.

## Usage

Settings are in [`config.py`](config.py). From the root of the repository, run:

```bash
python run.py
```

The default build takes about 7 minutes and writes about 375 MB to `output/`:

```
output/
├── stimuli/        # one PNG per stimulus
├── manifest.csv    # the part images in each stimulus
└── preview.gif     # randomly sampled stimuli
```

| Parts per stimulus | 1  | 2   | 3     | 4     | 5     | Total  |
| ------------------ | -- | --- | ----- | ----- | ----- | ------ |
| Stimuli            | 30 | 180 | 1,296 | 5,184 | 7,776 | 14,466 |

For a quick test, set `MAX_PARTS = 2` (210 stimuli, a few seconds). To rerun
into the same folder, set `OVERWRITE = True`.

The manifest lists the source image for each category:

```
fname,n_parts,body,head,antenna,arm-left,arm-right,legs
arm-left-2.png,1,,,,arm-left_2.png,,
head-2_antenna-3.png,2,,head_2.png,antenna_3.png,,,
body-1_head-2_antenna-3_arm-left-4_legs-5.png,5,body_1.png,head_2.png,antenna_3.png,arm-left_4.png,arm-right_4.png,legs_5.png
```

## Using your own images

Put one subfolder per part category in `INPUT_DIR`, then describe the
categories in `PARTS`.

Image requirements:

- One part per image, on a white or transparent background.
- Any size, but draw all parts at the same scale (parts are not resized
  relative to each other).
- PNG, JPEG, BMP or TIFF. Other files are skipped with a warning.
- Images are numbered from 1 in file-name order (`head_2` before `head_10`).
- Category names can't contain underscores. Use hyphens (e.g. `arm-left`).

Each category in `PARTS` has a `joint` (where it attaches) and `parents`
(where it can attach to, in order of preference). Points are
`(side, position)`: the side of the image, and the proportion along it (0 =
top/left, 1 = bottom/right). The point is the first non-background pixel
moving in from that side.

<p align="center">
  <img src="examples/joints.png" width="720" alt="A head's bottom joint snapping to the top point of a body">
</p>

- List parents before children. Earlier parts are drawn in front.
- The first part present anchors the stimulus. Combinations where a part has
  no parent present are skipped (e.g. robot head + legs, with no body).
- `PAIRED_PARTS` makes two categories always appear together and count as one
  part (e.g. left and right arms, matched by image number).

For example, a creature with heads on the left of the torso and tails on the
right:

```python
INPUT_DIR = 'my_parts'   # my_parts/torso/, my_parts/head/, my_parts/tail/

PARTS = {
    'torso': {},
    'head': {'joint': ('right', 0.5), 'parents': {'torso': ('left', 0.3)}},
    'tail': {'joint': ('left', 0.5), 'parents': {'torso': ('right', 0.4)}},
}

PAIRED_PARTS = {}
```

## Configuration

| Setting | Default | Description |
| ------- | ------- | ----------- |
| `INPUT_DIR` | `'stim/raw'` | Part images, one subfolder per category |
| `OUTPUT_DIR` | `'output'` | Where outputs are saved |
| `OVERWRITE` | `False` | Replace existing outputs |
| `PARTS` | robot parts | Each category's `joint` and `parents` |
| `PAIRED_PARTS` | `{'arm-left': 'arm-right'}` | Categories that always appear together |
| `MIN_PARTS` | `1` | Minimum parts per stimulus |
| `MAX_PARTS` | `None` | Maximum parts per stimulus (`None` for all) |
| `REQUIRED_PARTS` | `[]` | Categories every multi-part stimulus must include |
| `BACKGROUND_THRESHOLD` | `250` | Pixel value (0-255) at or above which a pixel is background |
| `INVERTED_GREYSCALE` | `True` | Light lines on black. `False` keeps original colours |
| `SCALING` | `'fixed'` | `'fixed'`: same part size in every stimulus. `'fit'`: each stimulus fills the image |
| `ALIGN_TO` | `None` | Category to centre stimuli on (`None` centres the whole stimulus) |
| `PADDING` | `0.05` | Margin around stimuli, as a proportion of image size |
| `EXPORT_SIZE` | `(750, 750)` | (height, width) of saved stimuli |
| `GIF_FRAMES` | `50` | Stimuli in the preview gif (`0` to skip) |
| `GIF_FRAME_DURATION` | `0.5` | Seconds per gif frame |
| `SEED` | `0` | Random seed for the gif |

With `'fixed'` scaling, the largest combination in the build sets the scale,
so changing `MAX_PARTS` changes part size in every stimulus.

## As a library

`build_stimuli` takes the settings above in lower case and returns the saved
file names:

```python
from compositional_stim_builder import build_stimuli
from config import PARTS, PAIRED_PARTS

fnames = build_stimuli(
    'stim/raw',
    'output/library-example',
    PARTS,
    paired_parts = PAIRED_PARTS,
    max_parts = 2,
)
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation and license

Cite with [`CITATION.cff`](CITATION.cff). Released under the [MIT license](LICENSE),
which covers the code and the robot part images.
