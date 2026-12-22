
### Import Libraries, Functions, Constants #############################

import numpy as np
import cv2
from os import listdir

### Functions ##########################################################

def fill_white(arr):
    """
    Fill whitespace between most extreme non-white values (not 255) in
    array black.
    :param arr: array to fill
    """

    # forwardpass to find first non-white pixel in row
    for lo in range(len(arr)):
        if arr[lo] != 255:
            break

    # backwardpass to find first non-white pixel in row
    for hi in reversed(range(len(arr))):
        if arr[hi] != 255:
            break

    # Fill between these pixels black
    arr[lo:hi+1] = 0

    return arr

def fill_shape(img, shade=0):
    """
    Fill shapes in image black.
    :param img: image to fill
    """

    # Images filled rowwise and colwise, respectively
    img_rf = np.copy(img)
    img_cf = np.copy(img)

    # For each row of pixels, fill whitespace
    for i in range(img.shape[0]):
        img_rf[i] = fill_white(img_rf[i])

    # For each col of pixels, fill whitespace
    for i in range(img.shape[1]):
        img_cf[:, i] = fill_white(img_cf[:, i])

    # Find pixels both rowwise and colwise filled as black
    fill_idx = (img_rf == 0) & (img_cf == 0)

    # Fill pixels with shade on a new image
    img_final = np.ones((img.shape))*255
    img_final[fill_idx] = shade

    return img_final

def fill_box(img, feat_cat, joint_locs):

    joints = joint_locs[feat_cat].keys()

    for joint in joints:

        # Side joint is placed on/from
        side = joint_locs[feat_cat][joint]['side']

        # Get axis to start joint search from, and indices for px arrays
        if side == 'top':
            axis = 0
            idxs = range(img.shape[1])
        elif side == 'bottom':
            axis = 0
            idxs = reversed(range(img.shape[1]))
        elif side == 'left':
            axis = 1
            idxs = range(img.shape[0])
        elif side == 'right':
            axis = 1
            idxs = reversed(range(img.shape[0]))


def fill_all(img_path, roi_codes, joint_locs, box_fill=True):
    """
    Fill all images in the img_path directory.
    """

    # Get feature categories from subdirectory names
    feat_cats = [
        f for f in listdir(f'{img_path}/stim/raw')
        if not ('.' in f)
    ]

    # For each feature category
    for feat_cat in feat_cats:

        # Get features names from .png file names
        feat_names = [
            f.split('.')[0]
            for f in listdir(f'{img_path}/stim/raw/{feat_cat}')
            if f != '.DS_Store'
        ]

        # Load and fill each feature image
        for feat_name in feat_names:

            if box_fill:

                img = cv2.imread(
                    f'{img_path}/roi/with_joints/{feat_cat}/{feat_name}.png',
                    cv2.IMREAD_GRAYSCALE
                )
                fill_box(img, feat_cat, joint_locs)

            else:

                # Load image in greyscale
                img = cv2.imread(
                    f'{img_path}/stim/raw/{feat_cat}/{feat_name}.png',
                    cv2.IMREAD_GRAYSCALE
                )

                # fill roi with category specific shade
                roi = fill_shape(img, shade=roi_codes[feat_cat])

                # save
                cv2.imwrite(
                    f'{img_path}/roi/raw/{feat_cat}/{feat_name}.png',
                    roi
                )

def rect_roi(img):
    """
    Get min and max corners of a ractangle that covers black pixels in
    an image
    :param img: greyscale image array to get roi corners for
    """

    corners = [
        [np.min(np.where(img == 0)[0]), np.min(np.where(img == 0)[1])],
        [np.max(np.where(img == 0)[0]), np.max(np.where(img == 0)[1])],
    ]

    return corners

def get_roi_offset(img, coord):
    """
    Get ROI offset from feature image
    :param img: greyscale image array to get roi corners for
    :param coord: coordinates for the edges of img
    """
    return coord - np.array(rect_roi(img))
