from itertools import combinations, product
from numbers import Integral

from compositional_stim_builder.parts import SIDES

#######################################################################
### Configuration Checks ##############################################
#######################################################################

def check_point(point, name):
    """
    Check that a joint point is a valid (side, position) pair.

    Arguments
    ---------
    point : tuple
        (side, position) pair.
    name : str
        Description of the point, used in error messages.
    """
    if not (isinstance(point, (tuple, list)) and len(point) == 2):
        raise ValueError(f"{name} must be a (side, position) pair.")
    side, position = point
    if side not in SIDES:
        raise ValueError(
            f"{name} has side '{side}', but must be one of {SIDES}."
        )
    if (
        isinstance(position, bool) or
        not isinstance(position, (int, float)) or
        not 0 <= position <= 1
    ):
        raise ValueError(
            f"{name} has position {position}, but must be between 0 "
            "and 1."
        )

def check_parts_config(parts_config, paired_parts):
    """
    Check that the PARTS and PAIRED_PARTS configuration is valid.

    Arguments
    ---------
    parts_config : dict
        Maps each part category to its 'joint' and 'parents' (see
        config.py).
    paired_parts : dict
        Maps part categories to the categories they always appear with.
    """
    categories = list(parts_config)
    for i, (category, spec) in enumerate(parts_config.items()):

        # Underscores separate parts in stimulus file names, and
        # slashes would create subdirectories
        if '_' in category:
            raise ValueError(
                f"Part category '{category}' contains an underscore, "
                "which is used to separate parts in stimulus file "
                "names. Rename it (e.g., with a hyphen)."
            )
        if not category or '/' in category or '\\' in category:
            raise ValueError(
                f"Part category '{category}' must be a non-empty folder "
                "name without slashes."
            )

        parents = spec.get('parents', {})

        # Joint and parents must be given together
        if bool(parents) != ('joint' in spec):
            raise ValueError(
                f"PARTS['{category}'] must have both 'joint' and "
                "'parents', or neither."
            )
        if not parents:
            continue
        check_point(spec['joint'], f"PARTS['{category}']['joint']")

        # Parents must be listed earlier in PARTS
        for parent, point in parents.items():
            if parent not in categories[:i]:
                raise ValueError(
                    f"Parent '{parent}' of '{category}' must be a part "
                    "category listed before it in PARTS."
                )
            check_point(
                point, f"PARTS['{category}']['parents']['{parent}']"
            )

    for first, second in paired_parts.items():
        for category in (first, second):
            if category not in categories:
                raise ValueError(
                    f"PAIRED_PARTS category '{category}' is not in "
                    "PARTS."
                )

    # Each category can be in at most one pair
    paired = list(paired_parts) + list(paired_parts.values())
    repeated = sorted({c for c in paired if paired.count(c) > 1})
    if repeated:
        raise ValueError(
            "Each category can appear in only one PAIRED_PARTS pair, "
            f"once. Repeated: {', '.join(repeated)}"
        )

#######################################################################
### Combinations ######################################################
#######################################################################

def is_connected(categories, parts_config):
    """
    Check whether a set of part categories forms a connected stimulus.

    The first category (in PARTS order) anchors the stimulus, and every
    other category must have at least one of its parents present.

    Arguments
    ---------
    categories : list of str
        Categories in the stimulus, in PARTS order.
    parts_config : dict
        Maps each part category to its 'joint' and 'parents'.

    Returns
    -------
    connected : bool
        True if every part attaches to the stimulus.
    """
    for category in categories[1:]:
        parents = parts_config[category].get('parents', {})
        if not any(parent in categories for parent in parents):
            return False
    return True

def get_combinations(
        parts,
        parts_config,
        paired_parts=None,
        min_parts=1,
        max_parts=None,
        required_parts=None
    ):
    """
    List every connected combination of part instances.

    Arguments
    ---------
    parts : dict
        Maps each category to a list of Part objects.
    parts_config : dict
        Maps each part category to its 'joint' and 'parents'.
    paired_parts : dict, optional
        Maps part categories to the categories they always appear with.
        Pairs count as one part, and instances are matched by number.
    min_parts : int, optional
        Minimum number of parts per stimulus.
    max_parts : int, optional
        Maximum number of parts per stimulus. If None, all categories
        can be included.
    required_parts : list of str, optional
        Categories that every multi-part stimulus must include.

    Returns
    -------
    combs : list of list
        Each combination is a list of Part objects in PARTS order.
    """
    paired_parts = paired_parts or {}
    required_parts = required_parts or []
    check_parts_config(parts_config, paired_parts)

    # Categories that vary independently (paired categories follow
    # their partner)
    categories = list(parts_config)
    units = [c for c in categories if c not in paired_parts.values()]

    # Check combination settings
    if isinstance(required_parts, str):
        raise ValueError(
            f"REQUIRED_PARTS must be a list (e.g., ['{required_parts}'])."
        )
    if max_parts is None:
        max_parts = len(units)
    for name, value in (('MIN_PARTS', min_parts), ('MAX_PARTS', max_parts)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} ({value}) must be a whole number.")
    if not 1 <= min_parts <= max_parts:
        raise ValueError(
            f"MIN_PARTS ({min_parts}) must be at least 1 and no more "
            f"than MAX_PARTS ({max_parts})."
        )
    if min_parts > len(units):
        raise ValueError(
            f"MIN_PARTS ({min_parts}) is more than the number of part "
            f"categories ({len(units)}, counting pairs as one)."
        )
    for category in required_parts:
        if category not in units:
            raise ValueError(
                f"REQUIRED_PARTS category '{category}' must be in PARTS "
                "(and not the second category of a PAIRED_PARTS pair)."
            )

    # Paired categories need matching numbers of instances
    for first, second in paired_parts.items():
        if len(parts[first]) != len(parts[second]):
            raise ValueError(
                f"Paired categories '{first}' and '{second}' have "
                f"different numbers of images ({len(parts[first])} and "
                f"{len(parts[second])})."
            )

    combs = []
    for n_parts in range(min_parts, min(max_parts, len(units)) + 1):
        for subset in combinations(units, n_parts):

            # Multi-part stimuli must include required parts
            if n_parts > 1 and not set(required_parts) <= set(subset):
                continue

            # Add paired categories, except to single-part stimuli
            present = set(subset)
            if n_parts > 1:
                present |= {
                    paired_parts[c] for c in subset if c in paired_parts
                }
            present = [c for c in categories if c in present]

            # Skip combinations with unattached parts
            if not is_connected(present, parts_config):
                continue

            # Every combination of instances across the categories
            for instances in product(*[parts[c] for c in subset]):
                chosen = {part.category: part for part in instances}
                for c in present:
                    if c not in chosen:
                        partner = [
                            k for k, v in paired_parts.items() if v == c
                        ][0]
                        chosen[c] = parts[c][chosen[partner].number - 1]
                combs.append([chosen[c] for c in present])

    return combs

def stimulus_name(comb, paired_parts=None):
    """
    Get the file name stem for a combination of parts, e.g.,
    'body-3_head-1_arm-left-2'. Paired categories are left out because
    they always match their partner.

    Arguments
    ---------
    comb : list
        Part objects in the combination.
    paired_parts : dict, optional
        Maps part categories to the categories they always appear with.

    Returns
    -------
    name : str
        File name stem.
    """
    paired = set((paired_parts or {}).values())
    return '_'.join(
        part.label for part in comb if part.category not in paired
    )
