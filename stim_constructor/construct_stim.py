
### Import Libraries, Functions, Constants #############################

import numpy as np
import cv2
from os import listdir
from stim_constructor.helper_funcs import try_mkdir, make_negative, save_data
from stim_constructor.eye_tracking import get_roi_offset

### Functions ##########################################################

def get_feature_list(fpath, priority=None, co_feats=None):
    """
    Get lists of feature categories and features from images at given
    path.
    :param fpath: path to top-level image directory
    """

    # Get feature categories from subdirectory names
    feat_cats_unord = [
        f for f in listdir(fpath)
        if not (('.' in f) or (f in co_feats.values()))
    ]

    # Order features by priority
    # (higher priority => added to canvas earlier)
    feat_cats = [0]*len(feat_cats_unord)
    for cat in feat_cats_unord:
        feat_cats[priority[cat]] = cat

    # Get feature names from each feature category
    feat_names = []
    for cat in feat_cats:

        # names from .png file names
        feats = [
            f.split('.')[0]
            for f in listdir(f'{fpath}/{cat}')
            if f != '.DS_Store'
        ]
        feat_names.append(feats)

    return feat_cats, feat_names

def get_mask_list(n_cats, min_feats=2, max_feats=None, required_cats=None):
    """
    Construct array of masks over feature categories
    :param n_cats: number of possible categories
    :param min_feats: (optional) minimum number of features
        per combination
    :param max_feats: (optional) maximum number of features
        per combination
    :param required_cats: (optional) categories that must be present
        in combinations
    """

    if np.sum(required_cats) > min_feats:
        print(f"""
            More required categories than minimum number of categories
            provided. Setting minimum number of categories to:
            {np.sum(required_cats)}
        """)

    # Create masks of every number and combination of feature categories
    masks = np.array(np.meshgrid(*[[0, 1]]*n_cats)).T.reshape(-1, n_cats)
    masks = masks.astype(bool)

    # remove masks with wrong dimensions
    masks = masks[np.sum(masks, axis=1) >= min_feats]
    if max_feats:
        masks = masks[np.sum(masks, axis=1) <= max_feats]

    # Only keep masks with the required categories,
    # unless only 1 feature in comb
    if required_cats.any():
        idx = (
            np.all(masks[:,required_cats], axis=1) |
            (np.sum(masks, axis=1) == 1)
        )
        masks = masks[idx]

    return masks

def add_cofeat_col(combs, feat_cats, co_feats):
    """
    Add matching feature column to combinations if any features in the
    current set of combinations is in co_feats (check config).
    :param combs: array of feature combinations
    :param feat_cats: feature categories present in this combination.
    """

    # Only add co-occuring feature if comb is supposed to have more
    # than one features
    if len(feat_cats) == 1:
        return combs

    # If category label is a key in co_feats, create a matching column
    # in combs with the key replaced with the value in co_feats.
    for i in range(len(feat_cats)):
        key = feat_cats[i]
        if key in co_feats.keys():
            new_col = np.char.replace(
                combs[:,i].astype(str),
                key,
                co_feats[key]
            )
            combs = np.column_stack((combs, new_col))

    return combs

def feature_combinations(
        fpath,
        min_feats = 2, 
        max_feats = None,
        required_cats = None,
        priority = None,
        co_feats = None
    ):
    """
    Get combination of features based on images at fpath.
    :param fpath: path to top-level image directory
    :param min_feats: (optional) minimum number of features
        per combination
    :param max_feats: (optional) maximum number of features
        per combination
    :param required_cats: (optional) categories that must be present
        in combinations
    """

    # List of feature categories and instances from image files
    feat_cats, feat_names = get_feature_list(
        fpath,
        priority = priority,
        co_feats = co_feats
    )

    # Masks determine categories present per combination
    masks = get_mask_list(
        len(feat_cats),
        min_feats = min_feats,
        max_feats = max_feats,
        required_cats = np.isin(feat_cats, required_cats)
        )

    # Get all combinations, and put in a single list
    feat_combs = []
    for mask in masks:

        # Get features and combinations for given mask
        feats = list(np.array(feat_names, dtype=object)[mask])
        combs = np.array(np.meshgrid(*feats)).T.reshape(-1, len(feats))

        # Add co-occuring feature column
        combs = add_cofeat_col(combs, np.array(feat_cats)[mask], co_feats)

        # Add to full list of combs
        feat_combs.extend(list(combs))

    return feat_combs, feat_cats

def center_in_canvas(coords, canvas, by_feature=-1):
    """
    Aligns coordinates of image to the center of the provided canvas.
    :param coords: coordinates to be transformed
    :param canvas: canvas to align coordiantes to
    :param by_feature: (optional) which feature (index is coords) to
        center by. Leave as -1 to center by whole image.
    """

    # Center by combined image
    if by_feature == -1:

        # Image height and width
        img_h = np.max(coords[:,:,0]) - np.min(coords[:,:,0])
        img_w = np.max(coords[:,:,1]) - np.min(coords[:,:,1])

    # Center by given feature
    else:

        # Feature height and width
        img_h = np.max(coords[by_feature,:,0]) - np.min(coords[by_feature,:,0])
        img_w = np.max(coords[by_feature,:,1]) - np.min(coords[by_feature,:,1])

    # Image and canvas sizes
    img_size = np.array([img_h, img_w])
    canvas_size = np.array(list(canvas.shape))

    # Align coordinates to top left of canvas before transforming.
    coords = align_to_corner(coords, by_feature=by_feature)

    # Transform coordinates to align centers
    trans = ((canvas_size - img_size)/2).astype(int)
    coords += trans

    return coords

def align_to_corner(coords, by_feature=-1):
    """
    Aligns coordinates of image to the top right of any canvas.
    :param coords: coordinates to be transformed
    :param by_feature: (optional) which feature (index is coords) to
        align by. Leave as -1 to align by whole image.
    """

    # Align by combined image
    if by_feature == -1:
        coords[:,:,0] -= np.min(coords[:,:,0])
        coords[:,:,1] -= np.min(coords[:,:,1])

    # Align by given feature
    else:
        coords[:,:,0] -= np.min(coords[by_feature,:,0])
        coords[:,:,1] -= np.min(coords[by_feature,:,1])

    return coords

def transform_positive(arr):
    """
    If mimimum value of the array is negative, transform to positive.
    :param arr: array to transform
    """
    min_val = np.min(arr)
    if min_val < 0:
        arr -= min_val
    return arr

def get_fname(feat_comb, feat_cats, dir_name=False, co_feats=None):
    """
    Take in a list of feature names and produce standardized dir or
    file name.
    :param feat_comb: List of features to generate name for
    :param feat_cats: List of core feature categories that will appear
        in name
    :param dir_name: (optional) if true, produce category combination
        directory name instead of instance combination file name
    """

    # Comb with instance labels removed
    comb_core = np.array([feat.split('_')[0] for feat in feat_comb])

    name = []
    for cat in feat_cats:

        # Don't include co-occuring feature in name
        if cat in co_feats.values():
            continue

        # Is category in combination
        idx = np.where(cat == comb_core)[0]

        # If not, add 0 for instance number in category label
        if len(idx) == 0:
            name.append(f'{cat[:2]}-0')

        # If so, add instance number in category label
        else:
            ctg, ins = feat_comb[idx[0]].split('_')
            if dir_name:
                name.append('-'.join([ctg[:2], '1']))
            else:
                name.append('-'.join([ctg[:2], ins]))

    # Join into one string
    name = '_'.join(name)

    return name

def construct_all(
        img_path,
        roi = False,
        min_feats = 2,
        max_feats = None,
        export_size = None,
        canvas_size = None,
        required_cats = None,
        joint_locs = None,
        joint_codes = None,
        align_by_feature = None,
        shift = None,
        priority = None,
        co_feats = None,
        save = False,
        export_ext = '.png'
    ):
    """
    Construct all images based on feature images at img_path.
    :param img_path: path to images
    :param roi: (optional) if True, will construct ROI image
    """

    # How much will canvas be resized
    resize_prop = export_size[0]/canvas_size['comb'][0]

    # If constructing roi comb, save to roi dir
    if roi:
        type_dir = "roi"
    else:
        type_dir = "stim"

    # Get combinations of features
    feat_combs, feat_cats = feature_combinations(
        f'{img_path}/{type_dir}/with_joints',
        min_feats = min_feats,
        max_feats = max_feats,
        required_cats = required_cats,
        priority = priority,
        co_feats = co_feats
        )
    
    # Make feature combination dir if it does not exist
    if save:
        try_mkdir(f'{img_path}/{type_dir}/combs')

    # For each combination, construct image
    for feat_comb in feat_combs:

        # List to track transformed feature images. Add initial feature.
        transformed = [feat_comb[0].split("_")[0]]

        # Load in initial feature image and add to list
        imgs = [cv2.imread(
            f'{img_path}/{type_dir}/with_joints/{transformed[0]}/{feat_comb[0]}.png'
        )]

        # Get coordinates of borders of initial image
        coords = [np.array([[0, 0], [imgs[-1].shape[0], imgs[-1].shape[1]]])]

        # offset between roi and image size
        roi_off = [get_roi_offset(imgs[-1], coords[-1])]

        # Load new imgs and align coords based on already loaded imgs
        for feat in feat_comb[1:]:

            # Track that feature has been processed
            transformed.append(feat.split("_")[0])

            # Load new img and add to list
            cat = feat.split("_")[0]
            imgs.append(cv2.imread(
                f'{img_path}/{type_dir}/with_joints/{cat}/{feat}.png'
            ))

            # get coordiantes for new feature
            coords.append(
                np.array([[0, 0], [imgs[-1].shape[0], imgs[-1].shape[1]]])
            )

            # offset between roi and image size
            roi_off.append(get_roi_offset(imgs[-1], coords[-1]))

            # Look for joint present in previous images
            for i in range(len(imgs[:-1])):
                for joint in joint_locs[cat].keys():

                    # Ensure antenna is connected to head if head is
                    # present, and body if head is not present
                    if transformed[-1] == 'antenna':
                        if (
                            (joint == 'antenna_head') and
                            not ('head' in transformed[:-1])
                        ):
                            continue
                        elif (
                            (joint == 'antenna_body') and
                            ('head' in transformed[:-1])
                        ):
                            continue

                    # Where is the joint in the old image
                    bgr_code = np.array(joint_codes[joint])
                    joint_coord = imgs[i][:,:,:3] == bgr_code
                    joint_coord = list(np.where(np.all(joint_coord, axis=2)))

                    # If not there, search for next joint
                    if len(joint_coord[0]) == 0:
                        continue

                    # Align absolute position of old coords
                    joint_coord[0] += coords[i][0,0]
                    joint_coord[1] += coords[i][0,1]

                    # Get location of joint on new image
                    joint_coord_new = imgs[-1][:,:,:3] == bgr_code
                    joint_coord_new = np.where(np.all(joint_coord_new, axis=2))

                    # Align new image adn ROI to joint in old image
                    trans = np.array([
                        joint_coord[0] - joint_coord_new[0],
                        joint_coord[1] - joint_coord_new[1]
                    ]).flatten()
                    coords[-1] += trans

        # Initialise canvas

        if len(feat_comb) == 1:
            canvas = 255*np.ones((canvas_size['feat']))
        else:
            height = len([
                1 for feat in feat_comb
                if feat.split('_')[0] in ['legs', 'body', 'head', 'antenna']
            ])
            if height == 4:
                canvas = 255*np.ones((canvas_size['comb-tall']))
            else:
                canvas = 255*np.ones((canvas_size['comb']))

        # Center combined features in canvas
        coords = np.array(coords)
        coords = center_in_canvas(coords, canvas, by_feature=align_by_feature)

        # Finally the image can be shifted by some constant
        coords[:,:,0] -= int(canvas.shape[0]*shift[0]) # vertical shift
        coords[:,:,1] -= int(canvas.shape[1]*shift[1]) # horizontal shift

        # Get ROIs for features by subtracting offset from coords
        rois = coords - np.array(roi_off)

        # Print aligned feature images onto canvas
        for i in range(len(imgs)):
            idx = canvas[
                coords[i][0,0]:coords[i][1,0],
                coords[i][0,1]:coords[i][1,1]
            ] == 255
            canvas[
                coords[i][0,0]:coords[i][1,0],
                coords[i][0,1]:coords[i][1,1]
            ][idx] = imgs[i][:,:,2][idx]

        # Make image negative. Re-size image and ROIs
        canvas = make_negative(canvas)
        canvas = cv2.resize(canvas, export_size)
        rois = np.round(rois*resize_prop).astype(int)

        if save:

            # Save directory and file name
            fname = get_fname(
                feat_comb,
                feat_cats,
                co_feats = co_feats
            )
            dname = get_fname(
                feat_comb,
                feat_cats,
                dir_name = True,
                co_feats = co_feats)
            dpath = f'{img_path}/{type_dir}/combs/{dname}'
            try_mkdir(dpath)

            # Save ROIs
            if roi:

                # Reshape matrix for saving
                # produces: low (row), low (col), high (row), high (col)
                rois = rois.reshape(1, len(rois), -1)[0]
                rois = np.hstack((np.array([transformed]).T, rois))

                header = ['feat', 'lo_row', 'lo_col', 'hi_row', 'hi_col']
                save_data(rois, f'{dpath}/{fname}.csv', header=header)

            # Save image
            else:
                cv2.imwrite(f'{dpath}/{fname}{export_ext}', canvas)