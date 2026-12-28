"""Estimate a procedural backdrop from the outer part of a shot, never storing its pixels."""

import math

import cv2
import numpy as np


def border(shape):
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return (np.abs(2 * x + 1 - w) >= 0.66 * w) | (np.abs(2 * y + 1 - h) >= 0.78 * h)


def palette(pixels):
    # A fixed grid, frequency order and integer ties avoid a random k-means initialization.
    b = pixels.astype(np.int32) // 32
    buckets = (b[:, 0] * 8 + b[:, 1]) * 8 + b[:, 2]
    counts = np.bincount(buckets, minlength=512)
    result = []
    for index in np.argsort(-counts, kind="stable"):
        if not counts[index]:
            break
        rgb = np.rint(pixels[buckets == index].mean(axis=0)).astype(int)
        if all(np.sum((other - rgb) ** 2) >= 40**2 for other in result):
            result.append(rgb)
        if len(result) == 4:
            break
    return ["#%02X%02X%02X" % tuple(rgb) for rgb in result]


def _structure(gray, mask):
    edges = cv2.Canny(gray, 45, 105)
    edges[~mask] = 0
    lines = cv2.HoughLines(edges, 1, np.pi / 180, max(6, min(gray.shape) // 5))
    angle = None
    if lines is not None:
        for _, theta in lines[:32, 0]:
            a = round(math.degrees(float(theta))) - 90
            if 5 <= abs(a) <= 85:
                angle = a
                break
    # Look for a repeated high frequency pattern in the top and bottom strips.
    n = max(1, len(gray) // 10)
    band = np.vstack((gray[:n], gray[-n:])).astype(float)
    spectrum = np.mean(np.abs(np.fft.rfft(np.diff(band, axis=1), axis=1)), axis=0)
    freqs = np.arange(len(spectrum))
    region = freqs[(freqs >= max(2, gray.shape[1] // 12)) & (freqs < gray.shape[1] // 2)]
    pitch = None
    if region.size:
        peak = region[np.argmax(spectrum[region])]
        if spectrum[peak] > max(80, 5 * float(np.median(spectrum[region]))):
            pitch = (gray.shape[1] - 1) / float(peak)
    nlabels, _, stats, _ = cv2.connectedComponentsWithStats(((gray > 145) & mask).astype(np.uint8))
    dots = sum(2 <= a <= 0.01 * gray.size for a in stats[1:nlabels, cv2.CC_STAT_AREA])
    return angle, pitch, int(dots)


def lighting(images):
    """Find a brief high-contrast silhouette even if other anchors are well lit."""
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        mask = border(gray.shape)
        if not (~mask).any():
            continue
        centre = gray[~mask]
        dark = float((gray < 50).mean())
        silhouette = float((centre < 42).mean())
        if silhouette > 0.62 and (
            silhouette - (gray[mask] < 42).mean() > 0.16
            or ((centre < 15).mean() > 0.5 and dark > 0.62 and gray.max() > 80)
        ):
            return {
                "kind": "chiaroscuro_rim",
                "shadow_fill_threshold": round(min(0.9, 0.54 + dark * 0.4), 4),
                "rim_intensity": 2.4,
                "iris_emission_gain": 3.5,
            }
    return None


def estimate(images, width_px):
    """Use the median anchor for the pattern and all anchors for the border colours."""
    img = images[len(images) // 2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = border(gray.shape)
    edge = np.vstack([x[mask] for x in images])
    colors = palette(edge)
    angle, pitch, dots = _structure(gray, mask)
    sides = float((gray[mask] < 70).mean())
    centre = float((gray[~mask] < 42).mean()) if (~mask).any() else 0.0
    common = {"palette_hex": colors}
    if light := lighting([img]):
        return {**common, **light}
    if sides > 0.60 and (dots >= 4 or centre < 0.5) and (gray[mask] < 40).mean() > 0.48:
        return {
            **common,
            "kind": "volumetric_bokeh",
            "motif": "lights",
            "depth_m": 6.0,
            "light_count": min(200, max(12, 2 * dots)),
        }
    return {
        **common,
        "kind": "graphic_split",
        "angle_deg": angle,
        "halftone_pitch_px": None if pitch is None else round(pitch * width_px / img.shape[1], 2),
        "motif": "ink" if dots >= 8 else "flat",
    }
