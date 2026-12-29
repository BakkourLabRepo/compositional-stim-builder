from compositional_stim_builder import build_stimuli
from config import (
    INPUT_DIR,
    OUTPUT_DIR,
    OVERWRITE,
    PARTS,
    PAIRED_PARTS,
    MIN_PARTS,
    MAX_PARTS,
    REQUIRED_PARTS,
    BACKGROUND_THRESHOLD,
    INVERTED_GREYSCALE,
    SCALING,
    ALIGN_TO,
    PADDING,
    EXPORT_SIZE,
    GIF_FRAMES,
    GIF_FRAME_DURATION,
    SEED
)

#######################################################################
### Main ##############################################################
#######################################################################

if __name__ == '__main__':
    build_stimuli(
        INPUT_DIR,
        OUTPUT_DIR,
        PARTS,
        paired_parts = PAIRED_PARTS,
        min_parts = MIN_PARTS,
        max_parts = MAX_PARTS,
        required_parts = REQUIRED_PARTS,
        background_threshold = BACKGROUND_THRESHOLD,
        inverted_greyscale = INVERTED_GREYSCALE,
        scaling = SCALING,
        align_to = ALIGN_TO,
        padding = PADDING,
        export_size = EXPORT_SIZE,
        gif_frames = GIF_FRAMES,
        gif_frame_duration = GIF_FRAME_DURATION,
        seed = SEED,
        overwrite = OVERWRITE
    )
