"""Move a registered sheet at four-pixel pitch with an explicit rigid facial region."""

import numpy as np
from scipy import ndimage

from ..inbetween.warp import Surface, blank, meshgrid, resolve, sample
from ..performance.acting import smooth
from ..performance.plates import polygon
from ..performance.turn import align, unfold
from .motion import map_points, points, transform

STEP = 4


def weights(xy, head):
    eye = head[:2].mean(0)
    chin = head[5]
    down = chin - eye
    direction = down / np.linalg.norm(down)
    width = np.linalg.norm(head[0] - head[1])
    centre = eye + 0.34 * down
    x = ((xy - centre) @ np.array([direction[1], -direction[0]])) / width
    y = (xy - centre) @ direction / np.linalg.norm(down)
    inside = np.hypot(x / 0.88, y / 0.73)
    protected = 1 - smooth((inside - 0.9) / 0.27)
    # Explicitly cover both corners even when the mouth is unusually wide.
    for anchor in head[:5]:
        dist = np.linalg.norm(xy - anchor, axis=1)
        protected = np.maximum(protected, 1 - smooth((dist - 0.16 * width - STEP * 2) / (0.18 * width)))
    mapping = 1 - smooth((y - 0.34) / 0.69)
    return np.maximum(mapping, protected), protected


def distance_to_path(xy, path):
    """Closest link and barycentric coordinate of its orthogonal projection."""
    best = np.full(len(xy), np.inf)
    which = np.zeros(len(xy), int)
    position = np.zeros(len(xy))
    for i, edge in enumerate(np.diff(path, axis=0)):
        relative = xy - path[i]
        t = np.clip((relative @ edge) / (edge @ edge), 0, 1)
        d = np.sum((relative - t[:, None] * edge) ** 2, axis=1)
        closer = d < best
        best[closer] = d[closer]
        position[closer] = t[closer]
        which[closer] = i
    return best, which, position


class Sheet:
    def __init__(self, picture, row, pose, policies):
        self.size = picture.size
        w, h = self.size
        on = np.ones((h, w), bool)
        xy, faces = meshgrid(on, STEP)
        self.pose = pose
        self.xy = xy
        self.shape = (len(np.unique(xy[:, 1])), len(np.unique(xy[:, 0])))
        self.head, self.guard = weights(xy, pose.head)
        self.actor = np.ones(len(xy))
        self.backdrop = None
        if "outline" in row:
            mask = polygon((w, h), points(row["outline"]))
            if not np.any(mask):
                raise ValueError("outline is outside the drawing")
            self.backdrop = ~mask
            coverage = ndimage.map_coordinates(mask.astype(float), (xy - 0.5).T[::-1], order=0, mode="nearest")
            self.actor = np.maximum(self.guard, ndimage.gaussian_filter(coverage.reshape(self.shape), 3.5).ravel())
        self.paths = []
        soft = np.zeros(len(xy))
        for path, policy in zip(pose.strands, policies, strict=True):
            d, link, t = distance_to_path(xy, path)
            reach = policy["radius_px"]
            gain = np.exp(-0.5 * d / reach**2) * (1 - self.guard)
            keep = np.flatnonzero(gain > 0.001)
            self.paths.append((keep, link[keep], t[keep, None], gain[keep, None]))
            soft += gain
        self.priority = np.minimum(1, soft)
        self.denom = np.maximum(1, soft)[:, None]
        self.pixels = np.asarray(picture.convert("RGBA"))
        # Suppress the hard seam where the other key provides the continuation off this sheet.
        uy, ux = np.ogrid[0:h, 0:w]
        border = np.minimum(np.minimum(uy + 1, h - uy), np.minimum(ux + 1, w - ux))
        fade = 0.003 + 0.997 * smooth(border / (min(w, h) * 0.105))
        colour = self.pixels.astype(np.float32) * fade[..., None].astype(np.float32)
        self.surface = Surface(xy, faces, self.priority * 0.38, colour, np.zeros(2))
        self.residual = None
        span = np.linalg.norm(pose.head[1] - pose.head[0])

        def kernels(p):
            d = p[:, None] - pose.head
            return np.exp(-np.sum(d * d, axis=2) / (0.37 * span) ** 2)

        self.fit = kernels(xy) @ np.linalg.solve(kernels(pose.head) + np.eye(6) * 0.001, np.eye(6))

    def rigid(self, xy, target, blend):
        face = map_points(xy, self.pose.head, target.head)
        body = map_points(xy, self.pose.body, target.body)
        return body + blend[:, None] * (face - body)

    def project(self, target, fraction=0):
        moved = self.rigid(self.xy, target, self.head)
        moved = self.xy + (moved - self.xy) * self.actor[:, None]
        correction = np.zeros_like(moved)
        for src, dst, (keep, link, t, gain) in zip(self.pose.strands, target.strands, self.paths, strict=True):
            delta = dst - self.rigid(src, target, weights(src, self.pose.head)[0])
            correction[keep] += gain * ((1 - t) * delta[link] + t * delta[link + 1])
        m, d = transform(self.pose.head, target.head)
        base = self.xy @ m + d
        proposal = moved + correction / self.denom
        if self.residual is not None and fraction:
            # align() compared both pictures on this sheet's source grid. Push its
            # pixel offsets through the local map, including body and strand motion.
            dy, dx = np.gradient(proposal.reshape(*self.shape, 2), STEP, axis=(0, 1))
            flow = self.residual.reshape(*self.shape, 2)
            proposal += fraction * (flow[..., :1] * dx + flow[..., 1:] * dy).reshape(-1, 2)
        # Constrain late optical and strand corrections relative to the face similarity.
        # The similarity itself may freely rotate, translate and zoom.
        inv = m.T / np.sum(m[0] ** 2)
        grid = ((proposal - base) @ inv / STEP).reshape(*self.shape, 2)
        offset = unfold(grid).reshape(-1, 2) * STEP @ m
        offset *= 1 - self.guard[:, None]
        # Fit the six facial marks independently: limiting a strand must never move a lip.
        facial = self.fit @ (target.head - (self.pose.head @ m + d))

        def bounds(delta):
            # Upper bound for the Frobenius norm on both triangles of each cell.
            change = (delta @ inv / STEP).reshape(*self.shape, 2)
            dx = np.linalg.norm(np.diff(change, axis=1), axis=2)
            dy = np.linalg.norm(np.diff(change, axis=0), axis=2)
            return np.hypot(np.maximum(dx[1:], dx[:-1]), np.maximum(dy[:, 1:], dy[:, :-1]))

        face = bounds(facial)
        scale = min(1, 0.90 / max(1e-8, face.max()))
        facial *= scale
        face *= scale
        full = bounds(facial + offset)
        # Along the segment from the facial fit to the full field the norm is convex.
        limit = (0.97 - face) / np.maximum(1e-8, full - face)
        return base + facial + offset * min(1, limit.min())

    def register(self, other):
        """Match only residual texture motion after undoing the other drawing's large pose."""
        uv = self.project(other.pose)

        def rgba(a, coords):
            return sample(a, coords).reshape(*self.shape, 4)

        a = rgba(self.pixels, self.xy)
        b = rgba(other.pixels, uv)
        valid = np.minimum(a[..., 3], b[..., 3]) >= 254
        confidence = (1 - self.guard.reshape(self.shape)) * valid
        flow = align(a, b, np.zeros((*self.shape, 2)), confidence)
        # Guided propagation can re-enter a zero-confidence region. Apply the face guard last.
        self.residual = np.clip(flow.reshape(-1, 2), -3, 3) * STEP * confidence.reshape(-1, 1)

    def draw(self, pose, fraction):
        target = self.project(pose, fraction)
        image, depth = blank(self.size)
        self.surface.draw(target, image, depth)
        return image


def join(left, right, t, sheets=()):
    """Use the other exposure for a disocclusion. Extend the nearest drawn edge only for true holes."""
    a, b = np.float32((1 - t) ** 2.4), np.float32(t**2.4)
    ink = left * a + right * b
    missing = ink[..., 3] <= 0
    if missing.all():
        raise ValueError("no coverage between drawings")
    rgb = resolve(ink)[..., :3]
    if missing.any():
        distance, (y, x) = ndimage.distance_transform_edt(missing, return_indices=True)
        rgb[missing] = rgb[y[missing], x[missing]]
        # Fade to a clean plate *inside the hole*. Keep the other exposure's
        # surviving hair, even when a strand is on the very edge of its canvas.
        if any(sheet.backdrop is not None for sheet in sheets):
            paint = np.zeros((int(missing.sum()), 3), np.float32)
            weight = np.zeros((len(paint), 1), np.float32)
            for sheet, amount in zip(sheets, (a, b), strict=True):
                if sheet.backdrop is not None:
                    visible = sheet.backdrop[missing, None] * amount
                    paint += sheet.pixels[missing, :3] * visible
                    weight += visible
            spread = max(3, min(rgb.shape[:2]) * 0.047)
            alpha = (weight > 0) * smooth(distance[missing, None] / spread)
            # Smooth the ties between equally near border samples only in the extension.
            blur = ndimage.gaussian_filter(rgb.astype(np.float32), (2.4, 2.4, 0))[missing]
            edge = rgb[missing] + smooth(distance[missing, None] / 4) * (blur - rgb[missing])
            rgb[missing] = np.rint(edge * (1 - alpha) + alpha * paint / np.maximum(1e-12, weight)).astype(np.uint8)
    return rgb, int(missing.sum())
