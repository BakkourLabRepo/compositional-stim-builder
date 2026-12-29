import csv
import os
import time
from functools import partial
from numbers import Integral

import numpy as np

from compositional_stim_builder.parts import load_parts
from compositional_stim_builder.combinations import (
    check_parts_config,
    get_combinations,
    stimulus_name
)
from compositional_stim_builder.compose import (
    layout,
    extent,
    get_scale,
    render
)

# Names of outputs saved in the output directory
STIM_DIRNAME = 'stimuli'
MANIFEST_FNAME = 'manifest.csv'
GIF_FNAME = 'preview.gif'

#######################################################################
### Settings Checks ###################################################
#######################################################################

def check_settings(
        parts_config,
        background_threshold,
        scaling,
        align_to,
        padding,
        export_size,
        gif_frames,
        gif_frame_duration
    ):
    """
    Check that the appearance and preview settings are valid.

    Arguments
    ---------
    parts_config : dict
        Maps each part category to its 'joint' and 'parents'.
    background_threshold : int
        Minimum value (0-255) of every channel for a pixel to count as
        background.
    scaling : str
        'fixed' or 'fit'.
    align_to : str or None
        Category to centre stimuli on.
    padding : float
        Empty margin on each side as a proportion of the image size.
    export_size : tuple
        (height, width) of saved stimuli in pixels.
    gif_frames : int
        Number of stimuli in the preview gif.
    gif_frame_duration : float
        Seconds each gif frame is shown for.
    """
    if not 0 <= background_threshold <= 255:
        raise ValueError(
            f"BACKGROUND_THRESHOLD ({background_threshold}) must be "
            "between 0 and 255."
        )
    if scaling not in ('fixed', 'fit'):
        raise ValueError(
            f"SCALING must be 'fixed' or 'fit', not '{scaling}'."
        )
    if align_to is not None and align_to not in parts_config:
        raise ValueError(f"ALIGN_TO category '{align_to}' is not in PARTS.")
    if not 0 <= padding < 0.5:
        raise ValueError(
            f"PADDING ({padding}) must be at least 0 and less than 0.5."
        )
    if not (
        len(export_size) == 2 and
        all(
            isinstance(v, Integral) and not isinstance(v, bool) and v > 0
            for v in export_size
        )
    ):
        raise ValueError(
            f"EXPORT_SIZE ({export_size}) must be a (height, width) pair "
            "of positive integers."
        )
    if not (
        isinstance(gif_frames, Integral) and
        not isinstance(gif_frames, bool) and
        gif_frames >= 0
    ):
        raise ValueError(
            f"GIF_FRAMES ({gif_frames}) must be a whole number of at "
            "least 0."
        )
    if gif_frames and not gif_frame_duration > 0:
        raise ValueError(
            f"GIF_FRAME_DURATION ({gif_frame_duration}) must be more "
            "than 0."
        )

#######################################################################
### Outputs ###########################################################
#######################################################################

def prepare_output_dir(output_dir, overwrite=False):
    """
    Create the output directory, or clear previous outputs from it.

    Only files this package creates are removed: .png files in the
    stimuli subdirectory, the manifest and the preview gif.

    Arguments
    ---------
    output_dir : str
        Directory to save outputs to.
    overwrite : bool, optional
        If True, remove previous outputs. If False, raise an error if
        there are previous outputs.

    Returns
    -------
    stim_dir : str
        Path to the stimuli subdirectory.
    """
    stim_dir = os.path.join(output_dir, STIM_DIRNAME)
    previous = [
        os.path.join(stim_dir, f) for f in os.listdir(stim_dir)
        if f.endswith('.png')
    ] if os.path.isdir(stim_dir) else []
    previous += [
        os.path.join(output_dir, f) for f in (MANIFEST_FNAME, GIF_FNAME)
        if os.path.isfile(os.path.join(output_dir, f))
    ]

    if previous and not overwrite:
        raise FileExistsError(
            f"{output_dir} already contains outputs. Set OVERWRITE = "
            "True to replace them, or choose a different OUTPUT_DIR."
        )
    for fpath in previous:
        os.remove(fpath)

    os.makedirs(stim_dir, exist_ok=True)
    return stim_dir

def save_manifest(rows, categories, fpath, paired_parts=None):
    """
    Save a csv listing the source image of each part in each stimulus.

    Arguments
    ---------
    rows : list of tuple
        (file name, combination) for each stimulus.
    categories : list of str
        Part categories, used as columns.
    fpath : str
        Path to save the csv to.
    paired_parts : dict, optional
        Maps part categories to the categories they always appear with.
        Paired categories are not counted in n_parts.
    """
    paired = set((paired_parts or {}).values())
    with open(fpath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fname', 'n_parts'] + categories)
        for fname, comb in rows:
            sources = {
                part.category: os.path.basename(part.path) for part in comb
            }
            writer.writerow(
                [fname, len(set(sources) - paired)] +
                [sources.get(c, '') for c in categories]
            )

def save_gif(frames, fpath, frame_duration=0.5):
    """
    Save images as a looping gif.

    Arguments
    ---------
    frames : list of PIL.Image.Image
        Images to include, in order.
    fpath : str
        Path to save the gif to.
    frame_duration : float, optional
        Seconds each frame is shown for.
    """
    frames[0].save(
        fpath,
        save_all=True,
        append_images=frames[1:],
        duration=int(round(frame_duration*1000)),
        loop=0
    )

#######################################################################
### Main ##############################################################
#######################################################################

def build_stimuli(
        input_dir,
        output_dir,
        parts_config,
        paired_parts=None,
        min_parts=1,
        max_parts=None,
        required_parts=None,
        background_threshold=250,
        inverted_greyscale=True,
        scaling='fixed',
        align_to=None,
        padding=0.05,
        export_size=(750, 750),
        gif_frames=50,
        gif_frame_duration=0.5,
        seed=0,
        overwrite=False,
        verbose=True
    ):
    """
    Build every combination of part images and save them as stimuli.

    All settings are checked, part images loaded and combinations
    positioned before the output directory is touched, so configuration
    and image problems are reported without changing previous outputs.
    See config.py for a full description of each setting.

    Arguments
    ---------
    input_dir : str
        Directory with one subdirectory of images per part category.
    output_dir : str
        Directory to save stimuli, the manifest and the preview gif to.
    parts_config : dict
        Maps each part category to its 'joint' and 'parents'.
    paired_parts : dict, optional
        Maps part categories to the categories they always appear with.
    min_parts : int, optional
        Minimum number of parts per stimulus.
    max_parts : int, optional
        Maximum number of parts per stimulus (None for no limit).
    required_parts : list of str, optional
        Categories that every multi-part stimulus must include.
    background_threshold : int, optional
        Minimum value (0-255) of every channel for a pixel to count as
        background in images without transparency.
    inverted_greyscale : bool, optional
        If True, save inverted greyscale stimuli. Otherwise, keep the
        original colours on a white background.
    scaling : str, optional
        'fixed' to keep parts the same size in every stimulus, or 'fit'
        to scale each stimulus to fill the image.
    align_to : str, optional
        Category to centre stimuli on (None centres the whole stimulus).
    padding : float, optional
        Empty margin on each side as a proportion of the image size.
    export_size : tuple, optional
        (height, width) of saved stimuli in pixels.
    gif_frames : int, optional
        Number of random stimuli in the preview gif (0 for no gif).
    gif_frame_duration : float, optional
        Seconds each gif frame is shown for.
    seed : int, optional
        Random seed for sampling gif frames.
    overwrite : bool, optional
        Whether to replace previous outputs in output_dir.
    verbose : bool, optional
        Whether to print progress.

    Returns
    -------
    fnames : list of str
        File names of the saved stimuli.
    """
    # Check settings before loading images or touching outputs
    check_parts_config(parts_config, paired_parts or {})
    check_settings(
        parts_config,
        background_threshold,
        scaling,
        align_to,
        padding,
        export_size,
        gif_frames,
        gif_frame_duration
    )
    log = partial(print, flush=True) if verbose else (lambda *args: None)
    start = time.time()

    # Load part images and list combinations
    categories = list(parts_config)
    parts = load_parts(input_dir, categories, background_threshold)
    combs = get_combinations(
        parts,
        parts_config,
        paired_parts = paired_parts,
        min_parts = min_parts,
        max_parts = max_parts,
        required_parts = required_parts
    )
    if not combs:
        raise ValueError(
            "No combinations match the settings. Check MIN_PARTS, "
            "MAX_PARTS, REQUIRED_PARTS and the parents in PARTS."
        )
    n_images = sum(len(p) for p in parts.values())
    log(f"Building {len(combs)} stimuli from {n_images} part images")

    # Position every combination
    layouts = []
    for comb in combs:
        offsets = layout(comb, parts_config)
        centre, size = extent(comb, offsets, align_to)
        layouts.append((offsets, centre, size))

    # With fixed scaling, one scale fits the largest combination
    if scaling == 'fixed':
        largest = np.max([size for _, _, size in layouts], axis=0)
        fixed_scale = get_scale(largest, export_size, padding)

    # Choose stimuli for the preview gif
    rng = np.random.default_rng(seed)
    n_frames = min(gif_frames, len(combs))
    gif_idx = set(rng.choice(len(combs), n_frames, replace=False))
    frames = []

    # Render and save each stimulus
    stim_dir = prepare_output_dir(output_dir, overwrite)
    rows = []
    report_every = max(len(combs)//10, 1)
    for i, (comb, (offsets, centre, size)) in enumerate(
        zip(combs, layouts)
    ):
        if scaling == 'fixed':
            scale = fixed_scale
        else:
            scale = get_scale(size, export_size, padding)
        img = render(
            comb,
            offsets,
            centre,
            scale,
            export_size,
            inverted_greyscale = inverted_greyscale
        )
        fname = f'{stimulus_name(comb, paired_parts)}.png'
        img.save(os.path.join(stim_dir, fname))
        rows.append((fname, comb))
        if i in gif_idx:
            frames.append(img)

        if (i + 1) % report_every == 0 or i + 1 == len(combs):
            log(f"  saved {i + 1}/{len(combs)}")

    # Save manifest and preview gif
    save_manifest(
        rows,
        categories,
        os.path.join(output_dir, MANIFEST_FNAME),
        paired_parts
    )
    if frames:
        rng.shuffle(frames)
        save_gif(
            frames,
            os.path.join(output_dir, GIF_FNAME),
            gif_frame_duration
        )

    log(f"Saved to {output_dir} in {time.time() - start:.0f} s")
    return [fname for fname, _ in rows]
