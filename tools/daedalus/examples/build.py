"""A tiny synthetic doll. All points and radii below are in sheet pixels."""

from daedalus.geometry.loft import loft
from daedalus.tables import Sections


def assemble(ctx):
    yield from ctx.spec["parts"]
    crown = dict(
        center_px=[0, -1, 46],
        radii_px=[41, 39, 42],
        hem=[[-180, 81], [-78, 68], [-45, 36], [0, 40], [45, 36], [78, 68], [180, 81]],
    )
    yield dict(id="cap", type="dome", dome=crown, material="hair")
    for side, s in (("R", -1), ("L", 1)):
        for name, offset, material in (("arm", [32, 53, 74, 75], "coat"), ("leg", [18, 21, 23, 23, 23], "navy")):
            rows = ctx.section(name).data.copy()
            rows[:, 5] = [s * x for x in offset]
            limb = loft(name + "." + side, ctx.coords, Sections(rows), rows=18)
            limb.material = material
            yield limb
        forward = float(ctx.section("face").surface(14 * s, 55))
        eye = dict(shape="ellipsoid", center=[14 * s, forward, 55], radii=[3.5, 3, 5])
        yield dict(
            id="eye." + side,
            type="solid",
            material="eye",
            options=dict(primitives=[eye], bounds=[[6 * s, 21, 46], [22 * s, 44, 65]], step_px=1),
        )
        yield dict(
            id="curl." + side,
            type="strand",
            material="hair",
            dome=crown,
            curve=dict(
                points=[[15 * s, 10, 8], [35 * s, 25, 32], [36 * s, 22, 64], [44 * s, 19, 80]],
                width_px=[2, 9, 6, 0.2],
                depth_px=[1, 4, 3, 0.1],
                root_blend_px=20,
                section="lens",
            ),
        )
