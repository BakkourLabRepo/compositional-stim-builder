#######################################################################
### Paths #############################################################
#######################################################################

# Directory of part images, with one subdirectory per part category
# (e.g., stim/raw/head/head_1.png). Relative paths are relative to the
# directory run.py is called from
INPUT_DIR = 'stim/raw'

# Directory where stimuli, the manifest and the preview gif are saved
OUTPUT_DIR = 'output'

# Whether to overwrite existing outputs in OUTPUT_DIR
OVERWRITE = False

#######################################################################
### Parts #############################################################
#######################################################################

# Part categories (subdirectory names in INPUT_DIR) and how each one
# attaches to the others. Parts are placed and drawn in this order
# (earlier parts appear in front), so list parents before children.
#   'joint':   point on this part that attaches to its parent
#   'parents': candidate parents, in order of preference, with the
#              point on each parent this part attaches to. The first
#              parent present in the stimulus is used
# Points are given as (side, position): the side of the image the point
# is on ('top', 'bottom', 'left' or 'right'), and the proportion along
# that side (0 = top/left, 1 = bottom/right). The point is placed on
# the first non-background pixel found when moving in from that side.
# The first part present in a stimulus anchors it. Combinations where
# any other part has no parent present are skipped
PARTS = {
    'body': {},
    'head': {
        'joint': ('bottom', 0.5),
        'parents': {'body': ('top', 0.5)},
    },
    'antenna': {
        'joint': ('bottom', 0.5),
        'parents': {'head': ('top', 0.5), 'body': ('top', 0.5)},
    },
    'arm-left': {
        'joint': ('right', 0.5),
        'parents': {'body': ('left', 0.5)},
    },
    'arm-right': {
        'joint': ('left', 0.5),
        'parents': {'body': ('right', 0.5)},
    },
    'legs': {
        'joint': ('top', 0.5),
        'parents': {'body': ('bottom', 0.5)},
    },
}

# Parts that always appear together and count as one part. Instances
# are matched by file name order (e.g., arm-left_3 with arm-right_3).
# In single-part stimuli only the first part of the pair is shown
PAIRED_PARTS = {'arm-left': 'arm-right'}

#######################################################################
### Combinations ######################################################
#######################################################################

# Minimum and maximum number of parts per stimulus (paired parts count
# as one). Set MAX_PARTS to None to allow all categories
MIN_PARTS = 1
MAX_PARTS = None

# Parts that every multi-part stimulus must include (e.g., ['body']).
# Leave empty to allow any connected combination
REQUIRED_PARTS = []

#######################################################################
### Appearance ########################################################
#######################################################################

# Pixels with every channel at or above this value are treated as
# background. Ignored for images that contain transparent pixels,
# where fully transparent pixels are background instead
BACKGROUND_THRESHOLD = 250

# Convert stimuli to inverted greyscale (light lines on black). If
# False, original colours are kept on a white background
INVERTED_GREYSCALE = True

# How stimuli are scaled to the canvas:
#   'fixed': parts are the same size in every stimulus, with the canvas
#            sized to fit the largest combination
#   'fit':   each stimulus is scaled to fill the canvas
SCALING = 'fixed'

# Part category to centre stimuli on (e.g., 'body' keeps the body in
# the same place across stimuli). None centres the whole stimulus, as
# do stimuli without this part
ALIGN_TO = None

# Empty margin around stimuli as a proportion of the canvas size
PADDING = 0.05

# Size (height, width) of saved stimuli in pixels
EXPORT_SIZE = (750, 750)

#######################################################################
### Preview ###########################################################
#######################################################################

# Number of randomly sampled stimuli to include in the preview gif
# (set to 0 to skip the gif)
GIF_FRAMES = 50

# Seconds each gif frame is shown for
GIF_FRAME_DURATION = 0.5

# Random seed for sampling gif frames
SEED = 0
