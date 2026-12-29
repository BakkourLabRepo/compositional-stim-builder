import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

# File extensions treated as part images
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

# Sides a joint point can be placed on
SIDES = ('top', 'bottom', 'left', 'right')

#######################################################################
### Part Images #######################################################
#######################################################################

@dataclass
class Part:
    """
    A single part image (one instance of a part category).

    Attributes
    ----------
    category : str
        Part category (name of the subdirectory the image is in).
    number : int
        Instance number of the part within its category, starting at 1
        and following the natural sort order of file names.
    path : str
        Path to the image file.
    rgb : np.ndarray
        (height, width, 3) uint8 array of colour values, with any
        transparent pixels blended onto white.
    mask : np.ndarray
        (height, width) boolean array, True for foreground pixels.
    bbox : tuple
        (top, left, bottom, right) bounds of the foreground pixels,
        with bottom and right exclusive.
    """
    category: str
    number: int
    path: str
    rgb: np.ndarray
    mask: np.ndarray
    bbox: tuple = field(init=False)
    _points: dict = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self):
        rows = np.where(self.mask.any(axis=1))[0]
        cols = np.where(self.mask.any(axis=0))[0]
        self.bbox = (rows[0], cols[0], rows[-1] + 1, cols[-1] + 1)

    @property
    def label(self):
        """Category and instance number, e.g., 'head-3'."""
        return f'{self.category}-{self.number}'

    def point(self, side, position):
        """
        Get the (row, col) coordinates of a joint point on the part.

        The point is the first foreground pixel found when moving in
        from the given side, at the given proportion along that side.

        Arguments
        ---------
        side : str
            Side of the image the point is on ('top', 'bottom', 'left'
            or 'right').
        position : float
            Proportion along the side (0 = top/left, 1 = bottom/right).

        Returns
        -------
        point : np.ndarray
            (row, col) coordinates of the point.
        """
        key = (side, position)
        if key not in self._points:
            self._points[key] = find_point(
                self.mask, side, position, self.path
            )
        return self._points[key]

def find_point(mask, side, position, path=''):
    """
    Find the first foreground pixel moving in from one side of a mask.

    Arguments
    ---------
    mask : np.ndarray
        (height, width) boolean foreground mask.
    side : str
        Side to move in from ('top', 'bottom', 'left' or 'right').
    position : float
        Proportion along the side (0 = top/left, 1 = bottom/right).
    path : str, optional
        Image path, used in error messages.

    Returns
    -------
    point : np.ndarray
        (row, col) coordinates of the point.
    """
    height, width = mask.shape

    # Scan down/up a column for top/bottom, or along a row for
    # left/right
    if side in ('top', 'bottom'):
        col = int(round(position*(width - 1)))
        hits = np.where(mask[:, col])[0]
    else:
        row = int(round(position*(height - 1)))
        hits = np.where(mask[row, :])[0]

    # No foreground pixels at this point
    if len(hits) == 0:
        raise ValueError(
            f"No foreground pixels found on the {side} of {path} at "
            f"position {position}. Change this joint point in PARTS, "
            "or check that the image background is being detected "
            "(see BACKGROUND_THRESHOLD)."
        )

    if side == 'top':
        return np.array([hits[0], col])
    elif side == 'bottom':
        return np.array([hits[-1], col])
    elif side == 'left':
        return np.array([row, hits[0]])
    else:
        return np.array([row, hits[-1]])

def load_image(path, background_threshold=250):
    """
    Load an image as RGB values and a foreground mask.

    Images containing transparent pixels use transparency to define the
    background. Otherwise, pixels with every channel at or above
    background_threshold are treated as background.

    Arguments
    ---------
    path : str
        Path to the image file.
    background_threshold : int, optional
        Minimum value (0-255) of every channel for a pixel to count as
        background in images without transparency.

    Returns
    -------
    rgb : np.ndarray
        (height, width, 3) uint8 array of colour values, with any
        transparent pixels blended onto white.
    mask : np.ndarray
        (height, width) boolean array, True for foreground pixels.
    """
    # Apply any camera rotation stored in the file's metadata
    img = ImageOps.exif_transpose(Image.open(path))
    img.load()

    # Use transparency to find the background if any pixel is not
    # fully opaque
    has_alpha = (
        img.mode in ('RGBA', 'LA', 'PA') or
        (img.mode == 'P' and 'transparency' in img.info)
    )
    if has_alpha:
        rgba = np.asarray(img.convert('RGBA')).astype(float)
        alpha = rgba[:, :, 3:]/255
        if alpha.min() < 1:
            rgb = rgba[:, :, :3]*alpha + 255*(1 - alpha)
            return np.round(rgb).astype(np.uint8), alpha[:, :, 0] > 0

    # Otherwise, treat light pixels as background
    rgb = np.asarray(img.convert('RGB'))
    mask = ~np.all(rgb >= background_threshold, axis=2)
    return rgb, mask

def natural_sort_key(fname):
    """
    Sort key that orders numbers within strings numerically, so that
    'head_2' comes before 'head_10'.

    Arguments
    ---------
    fname : str
        String to generate a key for.

    Returns
    -------
    key : list
        List of lower-case text and integer chunks.
    """
    return [
        int(chunk) if chunk.isdigit() else chunk.lower()
        for chunk in re.split(r'(\d+)', fname)
    ]

def list_images(dpath):
    """
    List image files in a directory in natural sort order.

    Hidden files (e.g., .DS_Store) are ignored, and a warning is given
    for any other non-image files.

    Arguments
    ---------
    dpath : str
        Path to the directory.

    Returns
    -------
    fnames : list of str
        Image file names.
    """
    fnames, skipped = [], []
    for fname in os.listdir(dpath):
        full_path = os.path.join(dpath, fname)
        if fname.startswith('.') or not os.path.isfile(full_path):
            continue
        if fname.lower().endswith(IMAGE_EXTENSIONS):
            fnames.append(fname)
        else:
            skipped.append(fname)

    if skipped:
        warnings.warn(
            f"Ignoring non-image files in {dpath}: {', '.join(skipped)}"
        )
    return sorted(fnames, key=natural_sort_key)

def load_parts(input_dir, categories, background_threshold=250):
    """
    Load the part images for each category.

    Arguments
    ---------
    input_dir : str
        Directory with one subdirectory of images per part category.
    categories : list of str
        Part categories to load.
    background_threshold : int, optional
        Minimum value (0-255) of every channel for a pixel to count as
        background in images without transparency.

    Returns
    -------
    parts : dict
        Maps each category to a list of Part objects.
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(
            f"INPUT_DIR '{input_dir}' does not exist (relative paths "
            f"are relative to {os.getcwd()})."
        )

    # Warn about subdirectories that are not part categories
    subdirs = [
        d for d in os.listdir(input_dir)
        if os.path.isdir(os.path.join(input_dir, d))
        and not d.startswith('.')
    ]
    unused = sorted(set(subdirs) - set(categories))
    if unused:
        warnings.warn(
            f"Subdirectories of {input_dir} not listed in PARTS will be "
            f"ignored: {', '.join(unused)}"
        )

    parts, no_background = {}, []
    for category in categories:
        dpath = os.path.join(input_dir, category)
        if not os.path.isdir(dpath):
            raise FileNotFoundError(
                f"No directory for part category '{category}' in "
                f"{input_dir}. Found: {', '.join(sorted(subdirs))}"
            )

        fnames = list_images(dpath)
        if not fnames:
            raise ValueError(f"No images found in {dpath}.")

        # Load each image and check it has foreground pixels
        parts[category] = []
        for i, fname in enumerate(fnames):
            path = os.path.join(dpath, fname)
            rgb, mask = load_image(path, background_threshold)
            if not mask.any():
                raise ValueError(
                    f"{path} has no foreground pixels. Check that the "
                    "background is white (or transparent) and the part "
                    "is darker than BACKGROUND_THRESHOLD."
                )
            if mask[[0, 0, -1, -1], [0, -1, 0, -1]].all():
                no_background.append(path)
            parts[category].append(
                Part(category, i + 1, path, rgb, mask)
            )

    # Foreground in every corner suggests the background was missed
    if no_background:
        warnings.warn(
            "No background found in the corners of these images, so "
            "each may be treated as a solid rectangle. Use a white or "
            "transparent background, or lower BACKGROUND_THRESHOLD: "
            f"{', '.join(no_background)}"
        )

    return parts
