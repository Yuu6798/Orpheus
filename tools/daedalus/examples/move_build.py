"""A doll with yarn hair and a wide dress that sets off, walks and stops. Every table was made up for this doll.

    daedalus build examples/move_spec.json OUT

Four things move it: chains of bones for hair, sleeves and skirt (craft.sway), shares that hang them on these chains
(craft.weights), all helper bones at the joints (rig.helpers "full") and a walk with weight (motion.gait).
The viewer draws it with look.finish, and a gloss lies over the dress.
Points are (across, back, row) in pixels of the sheet: the front of the body has negative depths.
"""

import numpy as np

from daedalus.craft import forms, pen, trims, weights
from daedalus.craft import sway as W
from daedalus.craft.curves import curve, smoothstep, unit
from daedalus.craft.pieces import Frame, Piece, quad_uv, quads

# fmt: off
# Bodice: half width, front, back, widest, front power, back power, rows in front, at the side and behind
BODICE = [
    (9, -9, 9, 0, 2, 2, 94, 92, 91), (17, -13, 12, 0, 2, 2, 99, 97, 96), (28, -18, 16, 0, 2.2, 2.2, 109, 106, 106),
    (30, -21, 18, 0, 2.2, 2.2, 122, 122, 122), (25, -19, 17, 0, 2, 2, 142, 142, 142),
    (22, -17, 17, 0, 2, 2, 160, 160, 160), (27, -20, 21, 0, 2, 2, 176, 176, 176),
]
TRUNK = {"Spine": (182, 164), "Chest": (144, 124), "UpperChest": (118, 106)}  # rows where the share is 0, and 1
SKIRT = [(156, 23, 19), (170, 30, 26), (190, 39, 35), (215, 48, 44), (242, 56, 52), (268, 62, 58)]  # row, across, back
BELL = [(-0.10, 9.5), (0.25, 10.5), (0.6, 13.5), (1.0, 18), (1.18, 20.5)]  # way from elbow to wrist, radius
YARN = [(26, 14, 8), (38, 27, 9), (56, 35, 10), (78, 35, 11), (101, 33, 13), (124, 32, 14), (147, 32, 14), (170, 33, 14)]
YARN_ANGLES = range(100, 261, 20)  # degrees from the face
HANGS = 2  # the row of YARN from which the hair hangs
LEG, ARM = [13.5, 12, 10, 9.4, 8.6, 6.6, 6], [8.6, 7.6, 6.8, 6.4, 5.8, 5]  # radii from the root to the end
BARS = [("Chest", 114, 13, 17), ("Chest", 133, 11, 17), ("Spine", 156, 8, 16), ("Hips", 180, 10, 20)]
SATIN = [(-1, (26, 30, 38)), (-0.7, (6, 8, 12)), (-0.1, (0, 0, 0)), (0.3, (52, 56, 58)), (0.52, (112, 116, 112)),
         (0.7, (44, 48, 52)), (1, (10, 12, 16))]  # light that the dress throws back, from below (-1) to above
# fmt: on
SIDES = {"L": 1, "R": -1}
AXES = np.array([(1.0, 0, 0), (0, 0, 1.0), (0, 1.0, 0)])


def skirt(rows=34, around=48):
    """Rings from the waist to the hem. The 12 chains run down the valleys of the folds: cloth that lies nearer to the
    legs than the line between two chains would let them through."""
    a = 2 * np.pi * np.arange(around) / around
    row, across, back = curve(SKIRT, rows).T[..., None]
    wave = 1 - 0.05 * np.cos(12 * a) * np.linspace(0, 1, rows)[:, None]
    return np.stack(np.broadcast_arrays(wave * across * np.sin(a), -wave * back * np.cos(a), row), axis=-1)


class Doll:
    def __init__(self, ctx):
        self.ctx, self.sheet = ctx, Frame(ctx.coords)
        bones, px, floor = ctx.skeleton, ctx.coords.px_to_m, ctx.coords.floor_row
        self.at = {
            name: p / px * (1, 1, -1) + (0, 0, floor) for name, p in zip(bones.names, bones.rest, strict=True)
        }
        self.sway = ctx.sway(self.sheet, rate=240)  # at 120 a quick knee or wrist slips through the cloth

    def part(self, piece, name, material, shares):
        return self.sheet.part(piece, name, material, shares=shares)

    def limb(self, points, names, values, soft=9.0):
        """Shares along a limb. names are its joints, from the one before it to the end of its last bone."""
        for before, joint, after in zip(names, names[1:], names[2:], strict=False):
            ahead = unit(self.at[after] - self.at[before])
            values[joint] = smoothstep(-soft, soft, (points - self.at[joint]) @ ahead)
        return self.rig.shares(self.sheet.metres(points), values)

    # ---- Cloth and hair on chains

    def cloth(self, name, grid, columns, links, at, feel, **more):
        """A pipe of cloth, (rows, places around, 3), with a chain down some of its lines. Returns piece and shares."""
        rows, around, _ = grid.shape
        step, joints = around // columns, np.linspace(0, rows - 1, links + 1).round().astype(int)
        chains = [
            self.sway.chain(f"{name}.{i:02}", grid[joints, i * step], at, feel, **more) for i in range(columns)
        ]
        self.sway.sheet(chains, ring=True)  # what they avoid stays inside the ring
        inside = grid + 1.2 * unit(grid.mean(axis=1, keepdims=True) - grid)
        both = np.concatenate([grid, inside[::-1]])  # down the outside, around the hem and up again
        down = np.interp(np.arange(rows), joints, np.arange(links + 1))
        down, side = np.meshgrid(np.r_[down, down[::-1]], np.arange(around) / step, indexing="ij")
        piece = Piece(both.reshape(-1, 3), quads(2 * rows, around, ring=True), quad_uv(2 * rows, around, ring=True))
        table = weights.Table.one(both.size // 3, at)
        return chains, piece, weights.hang(weights.between(chains, side.ravel(), ring=True), down.ravel(), table)

    def skirt(self):
        # Half as thick again as the legs, or a thigh shows between two chains as soon as a knee goes up
        for s in SIDES:
            hip, knee, ankle = (self.at[f"{bone}.{s}"] for bone in ("Thigh", "Shin", "Foot"))
            thigh, shin, foot = (LEG[k] + 5 for k in (0, 3, 6))
            self.sway.bar("leg", f"Thigh.{s}", hip, knee, thigh, shin)
            self.sway.bar("leg", f"Shin.{s}", knee, ankle, shin, foot)
        return self.cloth("skirt", skirt(), 12, 5, "Hips", W.SKIRT, gap=1.5, avoid=("leg",))

    def bell(self, side):
        """A sleeve around the forearm. The arm must stay inside."""
        elbow, wrist = self.at[f"Forearm.{side}"], self.at[f"Hand.{side}"]
        u = unit(np.cross(wrist - elbow, (0, 1.0, 0)))
        v = unit(np.cross(wrist - elbow, u))
        self.sway.bar(f"arm.{side}", f"Forearm.{side}", elbow, wrist, ARM[3] + 3, ARM[-1] + 3)
        way, radius = curve(BELL, 22).T[..., None, None]
        a = np.radians(np.arange(0, 360, 11.25))[:, None]
        grid = elbow + way * (wrist - elbow) + radius * (np.cos(a) * u + np.sin(a) * v)
        more = dict(hang=f"Forearm.{side}", gap=1.0, avoid=(f"arm.{side}",))
        return self.cloth(f"bell.{side}", grid, 8, 3, f"Forearm.{side}", W.SLEEVE, **more)

    def yarn(self):
        """Thick yarn behind the head: a tube for every angle, each on its own chain, all of them one sheet of hair."""
        for bone, row, half, radius in BARS:
            self.sway.bar("trunk", bone, (-half, 0, row), (half, 0, row), radius)
        chains, pieces = [], []
        for i, angle in enumerate(np.radians(YARN_ANGLES)):
            path = np.array([(r * np.sin(angle), d - r * np.cos(angle), row) for row, r, d in YARN])
            feel = dict(feel=W.LONG_HAIR, hang="UpperChest", gap=5.0, avoid=("trunk",))
            chains.append(self.sway.chain(f"yarn.{i}", path[HANGS:], "Head", **feel))
            fine = curve(path, 50)
            thick = np.interp(np.linspace(0, 1, 50), [0, 0.2, 0.85, 1], [3, 7.2, 6.6, 3.6])
            pieces.append(trims.tube(fine, thick, 12, tip=0.6))
        self.sway.sheet(chains, 1.3, 0.1)
        return chains, pieces

    # ---- The parts, once all chains are declared

    def parts(self):
        self.ctx.picture("satin", pen.matcap(SATIN))
        chains, tubes = self.yarn()
        cloths = {"skirt": self.skirt(), **{f"bell.{s}": self.bell(s) for s in SIDES}}
        if "overskirt" in self.ctx.spec["materials"]:  # the two-layer example in sway_layers.py
            a = 2 * np.pi * np.arange(48) / 48
            outside = skirt() + 4 * np.stack((np.sin(a), -np.cos(a), np.zeros_like(a)), axis=-1)
            cloths["outer"] = self.cloth("outer", outside, 12, 5, "Hips", W.SKIRT, gap=1.5, avoid=("leg",))
        self.sway.hair_over_cloth(chains, cloths["skirt"][0])
        self.rig = weights.Rig.of(self.ctx.skeleton)

        for i, (chain, piece) in enumerate(zip(chains, tubes, strict=True)):
            n = len(piece.points)
            place = weights.rung(chain.rows, piece.points[:, 2])
            yield self.part(piece, f"yarn.{i}", "yarn", weights.hang([(chain.bones, 1.0)], place, one(n, "Head")))
        for name, (_, piece, shares) in cloths.items():
            material = {"skirt": "skirt", "outer": "overskirt"}.get(name, "dress")
            yield self.part(piece, name, material, shares)

        head: list[tuple] = [("head", "wood", (0, 0, 55), (31, 38, 32)), ("cap", "yarn", (0, 5, 49), (34, 37, 33))]
        head += [(f"eye.{s}", "dark", (12 * k, -30.5, 60), (3.0, 4.6, 1.8)) for s, k in SIDES.items()]
        for name, material, centre, radii in head:
            piece = trims.ball(centre, AXES, radii, 32, 21)
            yield self.part(piece, name, material, one(len(piece.points), "Head"))
        neck = trims.tube([(0, 0, 80), (0, 0, 100)], 7.5, 16)
        yield self.part(neck, "neck", "wood", self.trunk(neck.points))
        bodice = forms.Rings(BODICE).grid(64, 48)[2]
        bodice = Piece(bodice.reshape(-1, 3), quads(48, 64, ring=True), quad_uv(48, 64, ring=True))
        yield self.part(bodice, "bodice", "dress", self.trunk(bodice.points))
        a = np.radians(np.arange(0, 360, 6.0))
        belt = trims.tube(np.stack([24 * np.sin(a), -19.5 * np.cos(a), 0 * a + 158], 1), 2.6, 8, closed=True)
        yield self.part(belt, "belt", "cream", self.trunk(belt.points))
        for s in SIDES:
            yield from self.arm(s)
            yield from self.leg(s)

    def trunk(self, points):
        values = weights.by_row({**TRUNK, "Neck": (101, 95)}, points[:, 2])
        for s, k in SIDES.items():
            values[f"Clavicle.{s}"] = smoothstep(12, 30, k * points[:, 0]) * smoothstep(130, 112, points[:, 2])
        return self.rig.shares(self.sheet.metres(points), values)

    def arm(self, s):
        names = [f"{bone}.{s}" for bone in ("Clavicle", "UpperArm", "Forearm", "Hand", "Middle1")]
        path = curve([self.at[n] for n in names[1:4]], 40)
        for name, material, piece in (
            (
                "arm",
                "wood",
                trims.tube(path, np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, 6), ARM), 16, tip=0.5),
            ),
            ("puff", "dress", trims.ball(self.at[names[1]] * (1.02, 1, 1.03), AXES, (13, 12.5, 13.5), 28, 17)),
            ("hand", "wood", trims.ball(self.at[names[-1]], AXES, (5.4, 9.5, 6), 18, 13)),
        ):
            chest = {j: np.ones(len(piece.points)) for j in ("Spine", "Chest", "UpperChest", names[0])}
            yield self.part(piece, f"{name}.{s}", material, self.limb(piece.points, names, chest))

    def leg(self, s):
        names = ["Hips", *(f"{bone}.{s}" for bone in ("Thigh", "Shin", "Foot", "Toe"))]
        joints = [self.at[n] for n in names[1:4]]
        path = curve([*joints, joints[-1] + (0, 0, 9)], 60)  # on into the shoe
        leg = trims.tube(path, np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, 7), LEG), 20)
        yield self.part(leg, f"leg.{s}", "wood", self.limb(leg.points, names, {}))
        toe = self.at[names[-1]]
        shoe = trims.ball((toe[0], toe[1] + 11, 337), AXES, (9.5, 10, 27), 30, 19, power=2.6)
        shoe.points[:, 2] = np.minimum(shoe.points[:, 2], self.ctx.coords.floor_row)  # a flat sole
        values = {joint: np.ones(len(shoe.points)) for joint in names[1:4]}
        values[names[-1]] = smoothstep(8, -8, shoe.points[:, 1] - toe[1])
        yield self.part(shoe, f"shoe.{s}", "shoe", self.rig.shares(self.sheet.metres(shoe.points), values))


def one(n, bone):
    return weights.Table.one(n, bone)


def assemble(ctx):
    return Doll(ctx).parts()
