
from os import listdir, mkdir

def save_data(data, fpath, header=False):
    """
    This function saves data as a .csv.
    :param data: array to be saved. Header should be removed.
    :param fpath: path to save data at. Must end in .csv
    :param header: (optional) 1-d list or array of column names
    """
    line_str = ','.join(['{}']*len(data[0]))+'\n'
    f = open(fpath, 'w')
    if header:
        header = ','.join(header)+'\n'
        f.write(header)
    for line in data:
        f.write(line_str.format(*list(line)))
    f.close()

def try_mkdir(dpath):
    """
    Check if directory with given path exists, and if not, make it.
    :param dpath: Path to directory
    """

    # Get directory name and path to parent directory
    ppath = dpath.split('/')
    dname = ppath.pop(-1)
    ppath = '/'.join(ppath)

    # If directory doesn't exist, make it
    if not dname in listdir(ppath):
        mkdir(dpath)

def add_alpha(img):
    """
    Change full white pixels to zero alpha.
    :param img: image to add alpha channel to
    """

    # First create the image with alpha channel
    img = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)

    # Get alpha values (equal to R values)
    alpha_data = abs(255 - np.copy(img[:,:,2]))

    # Then assign the mask to the last channel of the image
    img[:, :, 3] = alpha_data

    return img

def make_negative(img):
    """
    Get negative of image.
    :param img: image to make negative
    """
    return abs(255 - img)
