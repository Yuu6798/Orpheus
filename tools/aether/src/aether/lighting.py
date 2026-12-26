"""Real 3DGS spherical harmonics and a local, opacity-weighted dancer light probe."""

import numpy as np

C0 = 0.28209479177387814


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def radiance(sh, directions):
    """Evaluate the channel-last 3DGS basis in the stage's local axes, looking from observer to splat."""
    terms = sh.shape[1]
    if terms not in (1, 4, 9, 16):
        raise ValueError("expected SH degree 0, 1, 2 or 3")
    color = 0.5 + C0 * sh[:, 0]
    if terms > 1:
        x, y, z = unit(directions).T
        terms_1 = [-y, z, -x]
        color += 0.4886025119029199 * np.einsum("in,nic->nc", terms_1, sh[:, 1:4])
    if terms > 4:
        xx, yy, zz = x * x, y * y, z * z
        terms_2 = [
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * zz - xx - yy),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (xx - yy),
        ]
        color += np.einsum("in,nic->nc", terms_2, sh[:, 4:9])
    if terms > 9:
        terms_3 = [
            -0.5900435899266435 * y * (3 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * zz - xx - yy),
            0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457994644658 * x * (4 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3 * yy),
        ]
        color += np.einsum("in,nic->nc", terms_3, sh[:, 9:16])
    return np.maximum(color, 0)


def probe(stage, camera, radius):
    """Gather visible radiance at the dancer. The rear hemisphere is measured relative to this camera."""
    delta = stage.mu - camera.dancer
    distance2 = np.einsum("ij,ij->i", delta, delta)
    mask = (distance2 <= radius**2) & (stage.opacity > 0)
    ambient = np.zeros(3)
    back = np.zeros(3)
    direction = np.zeros(3)
    if mask.any():
        dirs = unit(delta[mask])
        colors = radiance(stage.sh[mask], dirs @ stage.rotation)
        # A solid-angle proxy, bounded even if the dancer is inside a splat.
        area = stage.cov[mask].trace(axis1=1, axis2=2)
        weights = stage.opacity[mask] * area / (area + distance2[mask])
        ambient = np.average(colors, axis=0, weights=weights)
        rear = np.maximum(0, dirs @ unit(camera.dancer - camera.position))
        energy = weights * rear * (colors @ [0.2126, 0.7152, 0.0722])
        if energy.sum() > 0:
            direction = unit(np.sum(energy[:, None] * dirs, axis=0))
            back = np.average(colors, axis=0, weights=energy)
    # Keep chroma near neutral. Finish.light_tint consumes multipliers, rim_light consumes RGB in 0..255.
    hue = (ambient - ambient.mean()) / max(0.25, float(ambient.max()))
    strength = min(1.0, float(back.max()))
    return dict(
        T=camera.T,
        seconds=camera.seconds,
        samples=int(mask.sum()),
        ambient_rgb=ambient.tolist(),
        backlight_direction=direction.tolist(),
        backlight_rgb=back.tolist(),
        light_tint=dict(light=(1 + 0.32 * hue).tolist(), shadow=(1 + 0.52 * hue).tolist()),
        rim_light=dict(rgb=(255 * np.clip(back, 0, 1)).tolist(), strength=strength),
    )


def light_track(rows, radius):
    def keys(group, fields):
        return {name: [[row["seconds"], row[group][name]] for row in rows] for name in fields}

    return dict(
        schema_version="aether-stage-light/0.1",
        accepted=False,
        light_probe_radius_m=radius,
        frames=rows,
        light_tint=keys("light_tint", ("light", "shadow")),
        rim_light=keys("rim_light", ("rgb", "strength")),
    )
