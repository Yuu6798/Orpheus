"""Strain limiting on a skinned, triangulated cloth. No velocity or camera changes."""

import numpy as np
from scipy.spatial import KDTree


def neighbours(vertices, radius):
    """Limit the pair table before building it, including duplicated seams."""
    tree = KDTree(vertices, leafsize=16)
    pairs = (int(tree.count_neighbors(tree, radius)) - len(vertices)) // 2
    if pairs > 4194304:
        raise ValueError("too many nearby cloth points, check scale and duplicated vertices")
    return tree.query_pairs(radius, output_type="ndarray")


def structure(g):
    v, j, w, f = g
    links = np.sort(
        np.vstack(
            (
                f[:, [0, 1]],
                f[:, [1, 2]],
                f[:, [2, 0]],
                neighbours(v, 0.00255),
            )
        ),
        axis=1,
    )
    return np.unique(links.astype("i"), axis=0)
