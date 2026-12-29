import numpy as np
from PIL import Image

#######################################################################
### Layout ############################################################
#######################################################################

def layout(comb, parts_config):
    """
    Position each part so that it joins its parent.

    The first part is placed at (0, 0). Each later part is moved so
    that its joint point sits on the matching point of the first of its
    parents present in the combination.

    Arguments
    ---------
    comb : list
        Part objects in PARTS order.
    parts_config : dict
        Maps each part category to its 'joint' and 'parents'.

    Returns
    -------
    offsets : np.ndarray
        (n_parts, 2) array of (row, col) positions of each part image's
        top-left corner.
    """
    offsets = np.zeros((len(comb), 2), dtype=int)
    placed = {}
    for i, part in enumerate(comb):
        spec = parts_config[part.category]

        # Attach to the first parent present in the combination
        for parent, parent_point in spec.get('parents', {}).items():
            if parent in placed:
                j = placed[parent]
                target = comb[j].point(*parent_point) + offsets[j]
                offsets[i] = target - part.point(*spec['joint'])
                break

        placed[part.category] = i

    return offsets

def extent(comb, offsets, align_to=None):
    """
    Get the centre of a positioned combination and the size of canvas
    needed to fit its foreground pixels around that centre.

    Arguments
    ---------
    comb : list
        Part objects in PARTS order.
    offsets : np.ndarray
        (n_parts, 2) array of part positions (see layout).
    align_to : str, optional
        Category to centre on. If None, or if the category is not in
        the combination, the whole stimulus is centred.

    Returns
    -------
    centre : np.ndarray
        (row, col) coordinates of the centre.
    size : np.ndarray
        (height, width) of the smallest canvas that fits the stimulus
        when centred.
    """
    # Foreground bounds of each part in the combination's coordinates
    bounds = np.array([
        [part.bbox[0] + off[0], part.bbox[1] + off[1],
         part.bbox[2] + off[0], part.bbox[3] + off[1]]
        for part, off in zip(comb, offsets)
    ])
    lo = bounds[:, :2].min(axis=0)
    hi = bounds[:, 2:].max(axis=0)

    # Centre on the given category if present, otherwise the whole
    # stimulus
    categories = [part.category for part in comb]
    if align_to in categories:
        b = bounds[categories.index(align_to)]
        centre = (b[:2] + b[2:])/2
    else:
        centre = (lo + hi)/2

    size = 2*np.maximum(centre - lo, hi - centre)
    return centre, size

def get_scale(size, export_size, padding=0.05):
    """
    Get the scale factor that fits a canvas of the given size into the
    exported image, leaving a margin.

    Arguments
    ---------
    size : np.ndarray
        (height, width) of the canvas needed to fit the stimulus.
    export_size : tuple
        (height, width) of the exported image.
    padding : float, optional
        Empty margin on each side as a proportion of the export size.

    Returns
    -------
    scale : float
        Factor to multiply source pixel sizes by.
    """
    if not 0 <= padding < 0.5:
        raise ValueError(
            f"PADDING ({padding}) must be at least 0 and less than 0.5."
        )
    available = np.array(export_size)*(1 - 2*padding)
    return float(np.min(available/np.maximum(size, 1)))

#######################################################################
### Rendering #########################################################
#######################################################################

def render(
        comb,
        offsets,
        centre,
        scale,
        export_size,
        inverted_greyscale=True
    ):
    """
    Draw a positioned combination of parts as an image.

    Parts are drawn in PARTS order, with earlier parts in front of
    later ones. Only foreground pixels are drawn, so the background of
    each part image is see-through.

    Arguments
    ---------
    comb : list
        Part objects in PARTS order.
    offsets : np.ndarray
        (n_parts, 2) array of part positions (see layout).
    centre : np.ndarray
        (row, col) point placed at the centre of the image.
    scale : float
        Factor to resize the stimulus by.
    export_size : tuple
        (height, width) of the exported image.
    inverted_greyscale : bool, optional
        If True, return an inverted greyscale image. Otherwise, keep the
        original colours on a white background.

    Returns
    -------
    img : PIL.Image.Image
        Image of the stimulus.
    """
    # Canvas at the resolution of the part images, sized so that
    # resizing by scale gives the export size
    height, width = np.ceil(np.array(export_size)/scale).astype(int)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    filled = np.zeros((height, width), dtype=bool)

    # Shift parts so the centre lands in the middle of the canvas
    shift = np.round(np.array([height, width])/2 - centre).astype(int)

    for part, off in zip(comb, offsets):
        top, left = off + shift
        h, w = part.mask.shape

        # Clip the part image to the canvas
        r0, c0 = max(top, 0), max(left, 0)
        r1, c1 = min(top + h, height), min(left + w, width)
        if r0 >= r1 or c0 >= c1:
            continue
        mask = part.mask[r0 - top:r1 - top, c0 - left:c1 - left]
        rgb = part.rgb[r0 - top:r1 - top, c0 - left:c1 - left]

        # Draw foreground pixels not already covered by earlier parts
        draw = mask & ~filled[r0:r1, c0:c1]
        canvas[r0:r1, c0:c1][draw] = rgb[draw]
        filled[r0:r1, c0:c1] |= mask

    img = Image.fromarray(canvas)
    if inverted_greyscale:
        img = Image.eval(img.convert('L'), lambda v: 255 - v)

    # Resize to export size (PIL takes width, height)
    return img.resize(
        (export_size[1], export_size[0]), Image.Resampling.LANCZOS
    )
