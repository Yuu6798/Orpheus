"""A finished sheet to start from: 18 beats, five kinds of steps, a circle of both arms, two turns and a real stop.

It is written the way a sheet for a new song is written: step by step, with the hips, the chest, the face and the
hands of the same beat side by side. ``terpsichore dance demo`` writes it as JSON.
"""

from .sheet import SCHEMA


class Writer:
    """Rows of a sheet, one short call each."""

    def __init__(self, **head):
        rows = {k: [] for k in ("steps", "hips", "chest", "face", "arms", "stops", "front")}
        self.sheet: dict = {"schema_version": SCHEMA, **head, **rows}

    def step(self, name, beat, foot, **options):
        self.sheet["steps"].append(dict(step=name, beat=beat, foot=foot, **options))

    def hips(self, beat, height_cm, **angles):
        self.sheet["hips"].append(dict(beat=beat, height_cm=height_cm, **angles))

    def chest(self, beat, yaw=0, lean=0, open=0, **how):
        self.sheet["chest"].append(dict(beat=beat, yaw=yaw, lean=lean, open=open, **how))

    def face(self, beat, yaw=0, pitch=0, roll=0):
        self.sheet["face"].append(dict(beat=beat, yaw=yaw, pitch=pitch, roll=roll))

    def arm(self, arm, beat, pose, how="pass", **options):
        self.sheet["arms"].append(dict(beat=beat, arm=arm, pose=pose, how=how, **options))


def dance(bpm=150):
    w = Writer(title="sample", bpm=bpm, beats=18.2)
    # 0: stands, sinks and winds up.
    w.hips(0, 0.5)
    w.chest(0, open=-2)
    w.face(0, pitch=1)
    w.arm("RL", 0, "rest")
    w.hips(0.45, -6.5, pitch=12)
    w.chest(0.45, 8, 3, -18)
    w.face(0.45, pitch=2)
    w.arm("RL", 0.46, "wind_up", "soft", hand="relaxed")
    # 1-4: V step, left foot first, one arm after the other. Every landing is caught a third of a beat after it.
    w.step("v_step", 1, "L", forward=0.21, wide=0.27, narrow=0.09)
    for beat, deep, twist, tilt in ((1, -7, 12, -4), (2, -8, -12, 4), (3, -6.5, 9, -3), (4, -7.5, -9, 3)):
        w.hips(beat + 0.33, deep, twist=twist, tilt=tilt, pitch=8)
        w.hips(beat + 0.74, -2, pitch=2)
    w.chest(1.03, 24, 13, 8, how="hit")
    w.chest(1.55, 2, 2, -5)
    w.chest(2.03, -24, -13, 10, how="hit")
    w.chest(2.55, -2, -2, -8)
    w.chest(3.05, 14, 6, -20)
    w.chest(3.55, 0, 0, -4)
    w.chest(4.05, -14, -6, -22)
    w.chest(4.5, 6, 2, -4)
    w.face(1.05, 16, -8, -2.5)
    w.face(1.6, 4, -4)
    w.face(2.05, -16, -8, 2.5)
    w.face(2.6, -4, -4)
    w.face(3.1, 6, 2)
    w.face(4.1, -6, 2)
    w.arm("L", 1, "side_high", "hit", until=1.22)
    w.arm("R", 1.4, "low_front", hand="relaxed")
    w.arm("R", 2, "side_high", "hit", until=2.22)
    w.arm("L", 3, "gather_high", "beat")
    w.arm("R", 4, "gather_low", "beat")
    # 5-8: grapevine to the left. Both arms draw a large circle and meet in a clap.
    w.step("grapevine", 5, "L", first=0.34, cross=0.08, depth=0.24, cross_arc=0.12, second=0.32, strike=0.3, ball=24)
    w.hips(5.33, -5.5, twist=13, tilt=-4, pitch=4)
    w.hips(5.72, -1.5, twist=-4)
    w.hips(6.36, -8.5, twist=-13, tilt=3, pitch=11)
    w.hips(6.86, -1)
    w.hips(7.33, -4.5, twist=13, tilt=-4, pitch=2)
    w.hips(7.72, -0.5)
    w.hips(8.34, -9, twist=-10, tilt=-3, pitch=12)
    w.chest(4.98, 22, 13, 12, how="hit")
    w.chest(5.5, 6, -5)
    w.chest(6.02, 20, -8, -20)
    w.chest(6.55, 2, -6)
    w.chest(7.02, 20, 15, 15, how="hit")
    w.chest(7.5, 0, -6, 2)
    w.chest(7.98, -18, -10, -22, how="hit")
    w.chest(8.5, -4, 4, 2)
    w.face(4.95, 30, -3, -3)
    w.face(6.05, 18, -6, -1)
    w.face(7, 28, -8, -3)
    w.face(7.96, -3, -2, 2.5)
    w.face(8.55, 0, -3)
    for arm, late in (("L", 0), ("R", 0.05)):
        w.arm(arm, 4.98 + late, "side_low")
        w.arm(arm, 5.55 + late, "side")
        w.arm(arm, 6.10 + late, "crown", "soft")
        w.arm(arm, 7.05 + late, "side")
    w.arm("RL", 7.98, "clap", "hit", until=8.14, apart=0, reached=0.97, part=0.3)
    # 9-10: two stamps, the arms strike against each other.
    w.step(
        "stamps", 9, "R", beats=[0, 1], x=[0.33, 0.57], out=[14, 14], swing=0.54, lift=0.15, strike=0.7, land=-0.01,
        heel_in=8,
    )  # fmt: skip
    for beat, side, down, up in ((9, -1, "L", "R"), (10, 1, "R", "L")):
        w.hips(beat - 0.12, -1.5, twist=-5 * side)
        w.hips(beat + 0.31, -8.5, twist=-12 * side, pitch=17)
        w.chest(beat + 0.04, 24 * side, -13 * side, -26, how="hit")
        w.chest(beat + 0.55, -6 * side, 5 * side, 5)
        w.face(beat + 0.05, 4 * side, -2)
        w.face(beat + 0.55, 0, -5)
        w.arm(down, beat, "drum_down", "beat")
        w.arm(up, beat + 0.01, "drum_up", "beat")
    # 11-14: two pivot turns to the left. The pelvis is written through the turn, the face hurries ahead of it.
    w.step("pivot_turn", 11, "R", strike=0.3, length=0.27, pass_arc=0.16)
    w.arm("RL", 10.99, "push", "hit", until=11.18)
    turning = ((-0.42, -4), (-0.12, -5), (0.12, 2), (0.38, 32), (0.65, 90), (0.92, 148), (1.16, 177), (1.36, 182))
    for beat, from_, high in (
        (11, 0, (-2.5, -4, -1.7, -0.5, -0.5, -1, -1.5, -1.5)),
        (13, 180, (-0.5, 0, -0.5, -1, -1, -1, -1.5, -1.5)),
    ):
        for (late, facing), height in zip(turning, high, strict=True):
            w.hips(beat + late, height, facing=from_ + facing)
    for beat, yaw, lean, up in (
        (11.02, -14, -4, 8), (11.46, 21, 5, -10), (11.98, 5, 0, -11), (12.5, -3, -3, 3), (13.02, -21, -6, 8),
        (13.46, 21, 5, -10), (13.98, 3, 0, -9),
    ):  # fmt: skip
        w.chest(beat, yaw, lean, up)
    for beat, yaw in ((11.22, 2), (11.7, 150), (12.05, 180), (12.6, 180), (13.22, 182), (13.7, 330), (14.02, 360)):
        w.face(beat, yaw, -1)
    w.arm("L", 11.6, "turn_in", weight=0.2)
    w.arm("R", 11.66, "turn_in_low", weight=0.2)
    w.arm("RL", 12.3, "side_low")
    w.arm("L", 13, "side_front", "beat")
    w.arm("R", 13, "side_down", "beat")
    w.arm("L", 13.6, "turn_in", weight=0.2)
    w.arm("R", 13.66, "turn_in_low", weight=0.2)
    # 15-18: sinks, opens to the side, points up and stands still. After a whole turn 360 is the front again.
    w.sheet["front"].append([14.5, 360])
    w.hips(14.62, -1.5, twist=4)
    w.hips(15.1, -8.5, twist=-6, pitch=16)
    w.chest(15.05, -20, -8, -26)
    w.face(15.05, -8, 3)
    w.arm("RL", 15.05, "gather_low", "soft")
    w.step("step", 16, "R", out=0.44, lift=0.14, strike=0.45)
    w.hips(15.86, -3, twist=-2, pitch=3)
    w.hips(16.36, -8, twist=-8, tilt=3, pitch=8)
    w.chest(16, -10, 6, 10, how="hit")
    w.chest(16.5, -16, 9, 12)
    w.face(16, 0, -5, 1)
    w.face(16.5, 0, -7, 3)
    w.arm("R", 15.55, "up_ready")
    w.arm("R", 16, "point_up", "hit")
    w.arm("L", 16.02, "side_low", "hit")
    w.sheet["stops"].append([16.6, 18])
    return w.sheet
