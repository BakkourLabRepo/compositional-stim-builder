import numpy as np

# Path directory where images are loaded from and saved to
IMG_PATH = '/Users/euanprentis/Documents/feat_predict/stim'

# save images (useful to turn off for debugging)
SAVE = True

# Extension of exported file
EXPORT_EXT = '.png'

CONSTRUCTOR_CONFIG = {

    # Minimum and maximum number of features per item
    'min_feats': 2,
    'max_feats': 2,

    # Required feature in every conjunction
    'required_cats': ['body'],

    # Align image in canvas based on priority (below) of feature.
    # Set to -1 to align absed on whole image
    'align_by_feature': -1,

    # Feature categories which must co-occur
    'co_feats': {'arm-left'  : 'arm-right'},

    # Combined image size
    'canvas_size': {
        'feat':      (410, 410),
        'comb':      (1200, 1200),
        'comb-tall': (1600, 1600)
    },
    'export_size': (750, 750),

    # Shift position of stim in canvas by prioportion of canvas size
    'shift': (0, 0),

    # Locations of joints on each feature category.
    'joint_locs': {'antenna'   : {'antenna_head'  : {'side'    : 'bottom',
                                                     'position': 0.5},
                                  'antenna_body'  : {'side'    : 'bottom',
                                                     'position': 0.5001}},
                   'head'      : {'antenna_head'  : {'side'    : 'top',
                                                     'position': 0.5},
                                  'head'          : {'side'    : 'bottom',
                                                     'position': 0.5}},
                   'body'      : {'antenna_body'  : {'side'    : 'top',
                                                     'position': 0.5001},
                                  'head'          : {'side'    : 'top',
                                                     'position': 0.5},
                                  'arm_left'      : {'side'    : 'left',
                                                     'position': 0.5},
                                  'arm_right'     : {'side'    : 'right',
                                                     'position': 0.5},
                                  'leg_center'    : {'side'    : 'bottom',
                                                     'position': 0.5}},
                   'arm-left'  : {'arm_left'      : {'side'    : 'right',
                                                     'position': 0.5}},
                   'arm-right' : {'arm_right'     : {'side'    : 'left',
                                                     'position': 0.5}},
                   'legs'      : {'leg_center'    : {'side'    : 'top',
                                                     'position': 0.5}}},

    # BGR joint codes
    'joint_codes': {'antenna_head'   : [0, 0, 36],
                    'antenna_body'   : [0, 0, 40],
                    'head'           : [0, 0, 109],
                    'arm_left'       : [0, 0, 145],
                    'arm_right'      : [0, 0, 182],
                    'leg_center'     : [0, 0, 218]},

    # Category priorities
    'priority': {'antenna'   : 4,
                 'head'      : 1,
                 'body'      : 0,
                 'arm-left'  : 2,
                 'legs'      : 3}

}


# codes for eyetracking ROIs
ROI_CODES =  {'antenna'   : 30,
              'head'      : 60,
              'body'      : 90,
              'arm-left'  : 120,
              'arm-right' : 150,
              'legs'      : 180},


