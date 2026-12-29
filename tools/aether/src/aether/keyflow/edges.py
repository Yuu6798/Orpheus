"""Reconstruct only narrow holes and filter the silhouette band."""

import numpy as np


def _margin(source, op, size, ellipse=False):
    """Binary extrema. A 5x5 ellipse equals three full rows plus the column tips."""
    z = source.copy()
    for k in range(1, size + 1):
        op(z[:, k:], source[:, :-k], out=z[:, k:])
        op(z[:, :-k], source[:, k:], out=z[:, :-k])
    out = z.copy()
    for k in range(1, size + 1):
        row = source if ellipse and k == 2 else z
        op(out[k:], row[:-k], out=out[k:])
        op(out[:-k], row[k:], out=out[:-k])
    return out


def cracks(support, mask):
    near = _margin(support, np.maximum, 2, True)
    nearest = _margin(mask, np.maximum, 2, True)
    narrow = _margin(nearest, np.minimum, 2, True)
    fill = _margin(near, np.minimum, 1)
    return np.maximum(narrow, fill) - mask


def edge_only(image, mask):
    """Median and 3x3 Gaussian at a binary mask boundary. Modify only that band."""
    high = _margin(mask, np.maximum, 2)
    low = _margin(mask, np.minimum, 2)
    band = high != low
    if not band.any():
        return
    use = _margin(band, np.maximum, 1)
    y, x = np.nonzero(use)
    mixed = np.zeros_like(image)
    pad = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for start in range(0, len(y), 65536):
        end = start + 65536
        v, u = y[start:end], x[start:end]
        grid = np.stack([pad[v + i, u + j] for i in range(3) for j in range(3)], axis=2)
        grid.partition(4, axis=-1)
        # Round the median product once, then round the sum once, including ties.
        mid = grid[:, :, 4].astype(np.float32) * np.float32(0.70)
        raw = image[v, u].astype(np.float64)
        mixed[v, u] = np.rint((raw * float(np.float32(0.30)) + mid).astype(np.float32)).astype(np.uint8)
    # Integer weights sum to 256 on each axis. Reflect without duplicating the edge.
    pad = np.pad(mixed, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    y, x = np.nonzero(band)
    coeff = (37, 182, 37)
    total = np.full((len(x), 3), 32768, np.uint32)
    for i, a in enumerate(coeff):
        for j, b in enumerate(coeff):
            total += pad[y + i, x + j].astype(np.uint32) * (a * b)
    image[y, x] = total >> 16
