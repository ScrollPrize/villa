"""Six-connected components within (winding, side) groups in a 3-D tile."""

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label


def _components(values, mask, minimum):
    """Label all groups in one pass, ordering components by their first voxel."""
    background = np.iinfo(np.int64).min
    labels = label(np.where(mask, values, background), background=background, connectivity=1)
    sizes = np.bincount(labels.ravel())
    kept = np.flatnonzero(sizes[1:] >= minimum) + 1
    # Match the C-order numbering of separate ndi.label calls even when
    # singleton axes cause the multi-label implementation to transpose.
    first = np.full(sizes.size, labels.size, dtype=np.intp)
    np.minimum.at(first, labels.ravel(), np.arange(labels.size))
    groups = {}
    for component in kept[np.argsort(first[kept])]:
        key = int(values.flat[first[component]])
        groups.setdefault(key, []).append(component)
    return labels, groups, np.full(sizes.size, -1, np.int16)


def _propagate(ids, group, start, stop):
    # All queries and seeds lie in this box. Translation preserves SciPy's
    # Euclidean distances and coordinate tie order, including across holes.
    box = ndi.find_objects(group, max_label=1)[0]
    sub = ids[box]
    seeds = (sub >= start) & (sub < stop)
    rem = group[box] & ~seeds
    if rem.any():
        idx = ndi.distance_transform_edt(~seeds, return_distances=False, return_indices=True)
        sub[rem] = sub[tuple(axis[rem] for axis in idx)]


def label_branches(levels, sides, foreground, core, minimum):
    """Number branches by winding, side, then first voxel in raster order."""
    if not foreground.any():
        return np.full(levels.shape, -1, np.int16), []
    # Pack int32 levels and uint8 sides into int64. Sorting the result is
    # equivalent to sorting (level, side), with INT64_MIN free for background.
    values = levels.astype(np.int64) * 256 + sides
    labels, groups, node = _components(values, foreground, minimum)
    seeds, cores, seed = _components(values, core, minimum)
    keys = []
    splits = []
    for key in sorted(groups):
        split = len(cores.get(key, ())) > 1
        components = cores[key] if split else groups[key]
        start, stop = len(keys), len(keys) + len(components)
        if stop > np.iinfo(np.int16).max + 1:
            raise OverflowError("Local sheet IDs exceed int16 range")
        (seed if split else node)[components] = np.arange(start, stop, dtype=np.int16)
        keys.extend([divmod(key, 256)] * len(components))
        if split:
            splits.append((key, start, stop))

    ids = np.maximum(node[labels], seed[seeds])
    for key, start, stop in splits:
        _propagate(ids, foreground & (values == key), start, stop)
    return ids, keys
