from stim_constructor.add_joints import all_joints
from stim_constructor.construct_stim import construct_all
from stim_constructor.make_gif import any_combination
from config import (
    IMG_PATH,
    SAVE,
    CONSTRUCTOR_CONFIG
)

# Create copies of feature images with joints added
all_joints(
    IMG_PATH,
    CONSTRUCTOR_CONFIG['joint_locs'],
    CONSTRUCTOR_CONFIG['joint_codes']
)

# Create all feature combination images
construct_all(
    IMG_PATH,
    roi = False,
    save = SAVE,
    **CONSTRUCTOR_CONFIG
)

# Generate gif of stimuli
if SAVE:
    any_combination(
        f'{IMG_PATH}/stim/combs',
        IMG_PATH,
        100
    )