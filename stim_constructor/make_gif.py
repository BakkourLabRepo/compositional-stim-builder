
### MODULES ####################################################################
from os import listdir
import re
import numpy as np
import imageio

### FUNCTIONS TO CREATE GIF ####################################################

def sample_images(dpath, training=False, starts=[]):
    """
    Directly sample images for .gif

    :param dpath: path to image directory
    :param training: (optional) if True, only sample training starts
    :param starts: (optional) start instances for feat_predict training
    """

    # if sampling for feat_predict project,
    # sample start instances if not provided
    if training:
        if len(starts) == 0:
            starts = np.random.choice(6, 4, replace=False)+1

    # files in image directory
    img_list = []
    for f in listdir(dpath):

        # sample training states
        if training:
            feats = np.array([
                int(num)
                for num in re.sub('\D', '', f)
                if num != '0']
            )
            if not np.all(np.isin(feats, starts)):
                continue

        # Add image path to list
        img_list.append(f'{dpath}/{f}')

    return img_list

def check_feature_count(dname, target_n):
    """
    Check number of features from directory name

    :param dname: directory name to check
    """

    count = 0
    for num in re.sub('\D', '', dname):
        count += int(num)

    # Return False if count does not match target
    if count != target_n:
        return False
    else:
        return True


def get_img_list(dpath, training=None, starts=[], cats=[]):
    """
    Get image directories to sample images from, and sample images

    :param dpath: path to image directory
    :param training: (optional) if True, only sample training starts
    :param starts: (optional) start instances for feat_predict training
    :params cats: (optional) category assignment for feat_predict training
    """

    # Get image directory names
    if len(cats) == 0:
        dirs = listdir(dpath)
    else:
        dirs = ['bo-{}_he-{}_ar-{}_le-{}_an-{}'.format(*cats)]

    img_list = []
    for d in dirs:
        if d[0] == '.':
            continue

        # If there are three features, sample images from dir
        #if check_feature_count(dir, 3):
        img_list.extend(sample_images(f'{dpath}/{d}', training=training, starts=starts))

        # If sampling for feat_predict, just take first matching set
        if training:
            break

    return img_list

def create_gif(fname, img_list, n_imgs, allow_repeats=False):
    """
    Create .gif from a list of image file names.
    :param fname: file name of .gif to be created
    :param img_list: list of paths to images which will be sampled from for .gif
    :param n_imgs: number of images to include in .gif
    :param allow_repeats: (optional) allow images to repeat in .gif
    """

    if (n_imgs > len(img_list)) and (not allow_repeats):
        print(f"""
        Repeats not allowed, but requested n_imgs ({n_imgs}) less than number of
        images provided ({len(img_list)}). Setting n_imgs to {len(img_list)}.
        """)
        n_imgs = len(img_list)

    images = []
    for fpath in np.random.choice(img_list, n_imgs, replace=allow_repeats):
        images.append(imageio.imread(fpath))
    imageio.mimsave(fname, images, duration=2.5)

def any_combination(img_dpath, export_dpath, n_imgs):
    """
    Create .gif with any combination of features.

    :param img_dpath: path to image directory
    :param export_dpath: path to directory where .gif will be saved
    :param n_imgs: number of images to include in .gif
    """
    img_list = get_img_list(img_dpath)
    create_gif(f'{export_dpath}/stim_any-comb.gif', img_list, n_imgs)


def matched_training(img_dpath, export_dpath):
    """
    Generate matched .gifs for feat_predict training, with matched instances and
    category samples between training halves.

    :param img_dpath: path to image directory
    :param export_dpath: path to directory where .gif will be saved
    """

    # Sample starts to use for both conditions
    starts = np.random.choice(6, 4, replace=False)+1

    # Randomly assign feature categories to A, B, C, D, E
    cats = [0] # body is always A
    cats.extend(np.random.permutation(4)+1)
    half1 = np.array([1, 1, 1, 0, 0])
    half2 = np.array([1, 0, 0, 1, 1])

    # Training half 1
    img_list = get_img_list(
        img_dpath,
        training = True,
        starts = starts,
        cats = half1[cats]
    )
    create_gif(f'{export_dpath}/stim_training_half-1.gif', img_list, 100)

   # Training half 2
    img_list = get_img_list(
        img_dpath,
        training = True,
        starts = starts,
        cats = half2[cats]
    )
    create_gif(f'{export_dpath}/stim_training_half-2.gif', img_list, 100)
