
### Import Libraries, Functions, Constants #############################
import numpy as np
import cv2
from os import listdir
from stim_constructor.helper_funcs import try_mkdir

### Functions ##########################################################

def joint_loc(img, side, position):
    """
    Find the coordinates where a joint should be placed on the image.
    :param img: image to add joint to
    :param side: side of image to place joint on
    :param position: distance along side to place joint at
    """

    # Index of position on relevant dimension
    pos = int(np.ceil(position*img.shape[0])) - 1

    # Make -1 indices 0's
    if pos == -1:
        pos = 0

    # Get coords
    if side == 'top':
        y = np.where(np.all(img[:,pos,:] != 255, axis=1))[0][0]
        return y, pos

    elif side == 'bottom':
        y = np.where(np.all(img[:,pos,:] != 255, axis=1))[0][-1]
        return y, pos

    elif side == 'left':
        x = np.where(np.all(img[pos,:,:] != 255, axis=1))[0][0]
        return pos, x

    elif side == 'right':
        x = np.where(np.all(img[pos,:,:] != 255, axis=1))[0][-1]
        return pos, x

def add_joint(img, side, position, code):
    """
    Adds unique joint pixel to input image
    :param img: image to add joint to
    :param side: side of image to place joint on
    :param position: distance along side to place joint at
    :param code: unique BGR code for this joint type. Used to make
        connections in stim constructor.
    """

    # Get joint location
    coords = joint_loc(img, side, position)

    # Add joint pixel to image
    img[coords[0], coords[1], :] = code
    
    return img

def all_joints(img_path, joint_locs, joint_codes, roi=False):
    """
    Gets stimulus names from a directory of images, finds joint
    locations for each one, and saves locations as a .csv.
    :param img_path: path to stimulus directory
    :param joint_locs: dictionary of locations to place joints
    :param joint_codes: color of joint codes for each feature
    :param roi: (optional) if True, will add joints to ROI imgs
    """

    # If placeing joins on rois, use roi dir
    if roi:
        type_dir = "roi"
    else:
        type_dir = "stim"

    # Get feature categories from subdirectory names
    feat_cats = [
        f for f in listdir(f'{img_path}/{type_dir}/raw')
        if not ('.' in f)
    ]

    # Create directories that don't already exist
    try_mkdir(f'{img_path}/{type_dir}')
    try_mkdir(f'{img_path}/{type_dir}/with_joints')

    # For each feature category
    for feat_cat in feat_cats:
        try_mkdir(f'{img_path}/{type_dir}/with_joints/{feat_cat}')

        # Joint types for given feature
        joints = list(joint_locs[feat_cat].keys())

        # Get features names from .png file names
        stim_names = [
            f.split('.')[0]
            for f in listdir(f'{img_path}/{type_dir}/raw/{feat_cat}')
            if f != '.DS_Store'
        ]

        # Get joints for each feature instance
        for stim_name in stim_names:

            # Load image as array in BGR (NOTE: not RBG)
            img = cv2.imread(
                f'{img_path}/{type_dir}/raw/{feat_cat}/{stim_name}.png'
            )

            for joint in joints:

                # Get joint coordinates
                img = add_joint(
                    img,
                    code=joint_codes[joint],
                    **joint_locs[feat_cat][joint]
                )

            # Save image with joint pixels
            cv2.imwrite(
                f'{img_path}/{type_dir}/with_joints/{feat_cat}/{stim_name}.png',
                img
            )
