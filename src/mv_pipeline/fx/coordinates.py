"""Affine conversions for a post-EXIF image. Normalized 0 and 1 denote the outer edges."""


def pixel(u, extent):
    """Pixel centres are integers, so the left edge of the first pixel is -0.5."""
    return u * extent - 0.5


def ratio(x, extent):
    return (x + 0.5) / extent


def project_edge(u, source, output, scale, shift):
    """Project one normalized box edge with a matrix defined on pixel centres."""
    return ratio(scale * pixel(u, source) + shift, output)
