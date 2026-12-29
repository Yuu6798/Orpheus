"""The dance sheet: what a choreographer declares, beat by beat, before anything is calculated.

A sheet (JSON, ``terpsichore-dance/0.1``) says which steps are danced on which beat, how deep the hips go, how the
chest and the face turn, and where each hand is. It holds declarations only: how a body gets from one to the next is
the work of the other modules. Beats, centimetres for the height of the hips, metres on the floor, degrees; left and
right are the dancer's own. Every row may carry a ``note``.

    hips    height_cm  0 = legs just straight, -10 = ten centimetres deeper; late: beats by which the lowest point
                       comes after the turn written in the same row
            facing     where the pelvis looks (+ left; after a full turn go on counting, or write ``front``)
            twist, tilt, pitch    + left, + right hip up, + forward
    chest   yaw, lean, open       + left (against the pelvis), + to the left, + lifted / - rounded
    face    yaw, pitch, roll      + left (in the room), + chin down, + to the left
    arms    arm (R, L or RL), pose, hand, how, until (the pose is kept up to that beat), and options (``WAY``, ``POSE``)
    stops   [from, to]: nothing moves; every part keeps what its last row says, and both feet stay on the floor
    legs_apart_m   metres left between legs that cross: the knees open as far as that takes (without it they do not)
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..motion import number
from . import fingers, poses, steps, strokes

SCHEMA = "terpsichore-dance/0.1"
NEEDED = {"schema_version", "bpm", "beats", "steps"}
OPTIONAL = {
    "title", "note", "start_beat", "stance_m", "turn_out_deg", "end_on_right", "hips", "chest", "face", "arms",
    "poses", "stops", "lead", "front", "head_ride", "face_held", "ankle", "legs_apart_m",
}  # fmt: skip
LISTS = "steps", "hips", "chest", "face", "arms", "stops", "lead", "front", "face_held"
# Every number of a row: default, least and most.
TRACKS = {
    "hips": dict(
        height_cm=(0.0, -60, 20), facing=(0.0, -7200, 7200), twist=(0.0, -60, 60), tilt=(0.0, -30, 30),
        pitch=(0.0, -40, 60), late=(0.0, 0, 2),
    ),
    "chest": dict(yaw=(0.0, -75, 75), lean=(0.0, -45, 45), open=(0.0, -60, 45)),
    "face": dict(yaw=(0.0, -7200, 7200), pitch=(0.0, -45, 45), roll=(0.0, -28, 28)),
}  # fmt: skip
# What a row of the arms may say about the way to its pose (least and most; the first six change ``strokes.MANNER``) ...
WAY = dict(
    time=(0.08, 2), rise=(0.3, 0.7), over=(0, 0.5), part=(0, 4), apart=(-0.3, 0.3), bow=(-0.6, 0.6),
    reached=(0.5, 0.999),  # share of the path that is done on the beat of a hit
    creep=(0, 0.6),  # share of the path on which an arm that waits for its accent already creeps ahead
    wait=(0, 1),  # seconds by which the stroke starts later
    arc=(-60, 60),  # degrees the arm swings out to the side on the way
)  # fmt: skip
# ... and about the pose itself. These also hold while the pose is kept.
POSE = dict(
    grip=(0.001, 0.2),  # metres the hand may leave the written path here
    weight=(0, 3),  # how far the arm stays behind a turning chest (0 = held with the chest)
    plumb=(0, 1),  # how far the arm keeps to gravity and to the front instead of the leaning chest
    pin=(0, 1),  # how far the hand is held to the hip
    mouth=(0, 1),  # how far the hand is held to the head
    room=(0, 1),  # how far the hand stays where it is in the room on this beat: on a rope, at a wall
    close=(0, 1),  # how far a hand with its place on the body may come as close as written (0: kept out of the trunk)
    high=(0, 3),  # metres above the floor at which such a hand takes hold (0: where the pose has it)
    girdle=(0, 1.5),  # how far the collar bone goes along
    shrug=(-15, 25),  # degrees the shoulder is lifted
    roll=(-90, 90),  # degrees the palm is turned further
    curl=(0, 1),  # fingers: 0 straight, 1 closed
    firm=(0.3, 4),  # stiffness of the wrist
    drag=(0, 4),  # how far a loose hand trails
)
SPINE = 0.52  # share of the chest's turn that the lower spine takes over
PAIR = 0.3  # degrees the chest twists for one degree it leans to the side: a spine cannot do one without the other
SOFT = 0.15  # share of the drop that is left when the hardest catch of a landing is over
QUICKEST = 0.06  # seconds an arm needs from one pose to another. In less, the strokes of its joints pass each other
START = {"height_cm": 0.0}


def _plain(row, where):
    if not isinstance(row, dict):
        raise ValueError(f"{where}: every row is an object with a beat")
    row = {k: v for k, v in row.items() if k != "note"}
    return {**row, "beat": float(number(row.get("beat"), f"{where}: beat", -1e4, 1e4))}


def _fields(row, where, ranges, words=()):
    if unknown := set(row) - set(ranges) - set(words) - {"beat"}:
        raise ValueError(f"{where}: unknown {sorted(unknown)}. Known: {sorted([*ranges, *words])}")
    return {k: float(number(row[k], f"{where}: {k}", *ranges[k][-2:])) for k in ranges if k in row}


def _word(row, where, key, known, default):
    word = row.get(key, default)
    if word not in known:
        raise ValueError(f"{where} at beat {row['beat']:g}: unknown {key} {word!r}. Known: {', '.join(known)}")
    return word


def _in_order(rows, where):
    rows = sorted(rows, key=lambda r: r["beat"])
    for a, b in zip(rows[:-1], rows[1:], strict=True):
        if b["beat"] - a["beat"] < 1e-6:
            raise ValueError(f"{where}: two rows at beat {b['beat']:g}")
    return rows


def _track(sheet, name, start):
    """The rows of the hips, the chest or the face, with every number filled in."""
    fields = TRACKS[name]
    words = () if name == "hips" else ("how",)
    out = []
    for row in sheet.get(name) or [{"beat": start}]:
        row = _plain(row, name)
        given = _fields(row, f"{name} at beat {row['beat']:g}", fields, words)
        how = _word(row, name, "how", strokes.MANNER, "pass")
        out.append({"beat": row["beat"], **{k: v[0] for k, v in fields.items()}, **given, "how": how})
    return _in_order(out, name)


def _kept(row, beat):
    """The same row again at a later beat: nothing has moved."""
    row = {**row, "beat": beat, "how": "hold"}
    if "late" in row:
        row["late"] = 0.0
    if "options" in row:
        row["options"] = {k: v for k, v in row["options"].items() if k not in WAY}
    return row


def _in_reach(rows, where, beat_s):
    """An arm needs a moment to get from one pose to the next, also after a stop."""
    for a, b in zip(rows[:-1], rows[1:], strict=True):
        moves = any(a.get(k) != b.get(k) for k in ("upper", "fore"))
        left = (b["beat"] - a["beat"]) * beat_s - b["options"].get("wait", 0.0)
        if moves and left < QUICKEST:
            raise ValueError(f"{where} at beat {b['beat']:g}: {left * 1000:.0f} ms are left for the way from the row before")


def _arms(sheet, start, vocabulary, who):
    """The rows of both arms: directions of the bones for every pose, and how it is reached."""
    known = {name: poses.row(pose, who) for name, pose in vocabulary.items()}
    out, kept = {"R": [], "L": []}, {"R": [], "L": []}
    for row in sheet.get("arms") or [{"beat": start, "arm": "RL", "pose": "rest"}]:
        row = _plain(row, "arms")
        name = _word(row, "arms", "pose", known, None)
        pose = vocabulary[name]
        words = "arm", "pose", "hand", "how", "until"
        given = _fields(row, f"arms at beat {row['beat']:g}", {**WAY, **POSE}, words)
        filled = dict(
            known[name], beat=row["beat"], options={**pose.get("feel", {}), **given},
            hand=_word(row, "arms", "hand", fingers.CURL, pose.get("hand", "relaxed")),
            how=_word(row, "arms", "how", strokes.MANNER, "pass"),
        )  # fmt: skip
        sides = _word(row, "arms", "arm", ("R", "L", "RL", "LR"), None)
        for side in sides:
            out[side].append(filled)
            if "until" in row:
                end = number(row["until"], f"arms at beat {row['beat']:g}: until", row["beat"] + 0.01, 1e4)
                out[side].append(_kept(filled, float(end)))
                kept[side].append((row["beat"], float(end)))
    for rows in out.values():
        if not rows:
            hanging = dict(vocabulary["rest"]["feel"])
            rows.append(dict(known["rest"], beat=start, options=hanging, hand="relaxed", how="pass"))
    for side, times in kept.items():
        for a, b in times:
            if inside := [r["beat"] for r in out[side] if a + 1e-6 < r["beat"] < b - 1e-6]:
                raise ValueError(f"arm {side}: the pose of beat {a:g} is kept until {b:g}, but another row is at {inside[0]:g}")
    return {side: _in_order(rows, f"arm {side}") for side, rows in out.items()}


def _twos(sheet, name, form):
    """The entries of a list of pairs."""
    rows = sheet.get(name) or []
    if any(not isinstance(r, (list, tuple)) or len(r) != 2 for r in rows):
        raise ValueError(f"{name}: every entry is {form}")
    return rows


def _pairs(sheet, name, start, end):
    """Stretches of the dance: [from, to] in beats."""
    out = []
    for pair in _twos(sheet, name, "[from, to] in beats"):
        a, b = (float(number(v, name, start, end)) for v in pair)
        if b - a < 0.02 or (out and a < out[-1][1]):
            raise ValueError(f"{name}: [{a:g}, {b:g}] has to end after it starts, and start after the one before")
        out.append([a, b])
    return out


def _still(rows, a, b, where):
    """From ``a`` to ``b`` nothing moves: the last row is written again at ``b``."""
    before = [r for r in rows if r["beat"] <= a + 1e-6]
    inside = [r["beat"] for r in rows if a + 1e-6 < r["beat"] <= b + 0.03]
    if inside or not before:
        why = f"holds a row of {where} at beat {inside[0]:g}" if inside else f"comes before the first row of {where}"
        raise ValueError(f"the stop from {a:g} to {b:g} {why}")
    if (lowest := before[-1]["beat"] + before[-1].get("late", 0.0)) > a + 1e-6 and before[-1].get("late"):
        raise ValueError(f"the stop from {a:g} to {b:g} begins while the {where} still sink: until beat {lowest:g} (late)")
    rows.append(_kept(before[-1], b))
    rows.sort(key=lambda r: r["beat"])


def _standing(floor, stops):
    """In a stop the feet stay where they are."""
    for a, b in stops:
        for r in (*floor.swings, *floor.slides):
            if r["start"] < b - 1e-6 and r["end"] > a + 1e-6:
                when = f"{r['start']:g} to {r['end']:g}"
                raise ValueError(f"the stop from {a:g} to {b:g} holds a moving foot: {r['name']}, {when}")


def _later(rows):
    """Some heights a little later: the pelvis turns when it was told to, and the lowest point comes after.

    Legs catch a body hardest about 0.13 s after a landing, but it goes on sinking. Captured dancers are lowest
    0.24 s after it, and one landing differs from the next (0.13 to 0.39 s). Landings that all sink at once look alike.
    """
    if not any(r["late"] for r in rows):
        return rows
    turning = ("facing", "twist", "tilt", "pitch")
    t = np.array([r["beat"] for r in rows])
    late = t + np.array([r["late"] for r in rows])
    if len(rows) < 2 or (np.diff(late) < 0.05).any():
        n = int(np.argmax(np.diff(late) < 0.05)) if len(rows) > 1 else 0
        raise ValueError(f"hips at beat {t[n]:g}: with its late the lowest point meets the next row")
    height = PchipInterpolator(late, [r["height_cm"] for r in rows])
    turned = PchipInterpolator(t, [[r[k] for k in turning] for r in rows])
    out = []
    for n, r in enumerate(rows):
        if not r["late"]:
            out.append(r)
            continue
        low, z = r["height_cm"], float(height(t[n]))
        if 0 < n < len(rows) - 1 and rows[n - 1]["height_cm"] > low <= rows[n + 1]["height_cm"]:
            z = min(z, low + SOFT * (rows[n - 1]["height_cm"] - low))
        out.append({**r, "height_cm": z})
        if abs(t - late[n]).min() > 0.03:
            between = dict(zip(turning, map(float, turned(late[n])), strict=True))
            out.append({**r, "beat": float(late[n]), "height_cm": low, **between})
    return sorted(out, key=lambda r: r["beat"])


def _front(sheet):
    """Degrees that are added to where pelvis and face look, from a beat on."""
    turns = sorted(
        (float(number(b, "front", -1e4, 1e4)), float(number(d, "front", -7200, 7200)))
        for b, d in _twos(sheet, "front", "[beat, degrees]")
    )
    return lambda beat: next((d for b, d in reversed(turns) if b <= beat + 1e-6), 0.0)


def _leaders(sheet, start):
    """Which arm goes first, from a beat on."""
    lead = [[float(number(b, "lead", -1e4, 1e4)), s] for b, s in _twos(sheet, "lead", "[beat, R or L]")]
    if any(s not in ("R", "L") for _, s in lead):
        raise ValueError("lead: every entry is [beat, R or L]")
    return sorted(lead) or [[start, "R"]]


def _looks_ahead(hips, face):
    """A face that was not turned along would spin round on the way to its next row."""
    beats, facing = [r["beat"] for r in hips], [r["facing"] for r in hips]
    for r in face:
        off = r["yaw"] - float(np.interp(r["beat"], beats, facing))
        if abs(off) > 180:
            raise ValueError(
                f"face at beat {r['beat']:g}: looks {off:.0f} degrees away from the pelvis. "
                "After a full turn go on counting (360 is the front again), or write front"
            )


def _ends(rows, where, end):
    if rows[-1]["beat"] > end + 1e-6:
        raise ValueError(f"{where}: beat {rows[-1]['beat']:g} comes after the end of the dance at {end:g}")


def compiled(sheet, who):
    """Check a sheet and turn it into what ``solve.choreograph`` reads, for the character ``who``."""
    if not isinstance(sheet, dict) or sheet.get("schema_version") != SCHEMA:
        raise ValueError(f"a dance sheet needs schema_version {SCHEMA}")
    if missing := NEEDED - set(sheet):
        raise ValueError(f"the sheet lacks {sorted(missing)}")
    if unknown := set(sheet) - NEEDED - OPTIONAL:
        raise ValueError(f"unknown fields of the sheet: {sorted(unknown)}")
    if wrong := [k for k in LISTS if not isinstance(sheet.get(k, []), (list, tuple))]:
        raise ValueError(f"these fields hold a list of rows: {wrong}")
    bpm, beats = number(sheet["bpm"], "bpm", 40, 220), number(sheet["beats"], "beats", 0.5, 2000)
    start = float(number(sheet.get("start_beat", 0), "start_beat", -1e3, 1e3))
    end = start + beats
    own = sheet.get("poses", {})
    if not isinstance(own, dict):
        raise ValueError("poses: names, and what each of them means")
    for name, pose in own.items():
        poses.check(name, pose)
        _fields(pose.get("feel", {}), f"pose {name}: feel", {**WAY, **POSE})
    vocabulary = {**poses.POSES, **own}
    hips, chest, face = (_track(sheet, name, start) for name in TRACKS)
    # First of all where the front is: a stop keeps the direction of its last row, also when the count begins anew in it.
    front = _front(sheet)
    hips = [{**r, "facing": r["facing"] + front(r["beat"])} for r in hips]
    face = [{**r, "yaw": r["yaw"] + front(r["beat"])} for r in face]
    arms = _arms(sheet, start, vocabulary, who)
    stops = _pairs(sheet, "stops", start, end)
    parts = {"hips": hips, "chest": chest, "face": face, "arm R": arms["R"], "arm L": arms["L"]}
    for a, b in stops:
        for where, rows in parts.items():
            _still(rows, a, b, where)
    for where, rows in parts.items():
        _ends(rows, where, end)
    for side, rows in arms.items():
        _in_reach(rows, f"arm {side}", 60 / bpm)
    _looks_ahead(hips, face)
    moves = [_plain(row, "steps") for row in sheet["steps"]]
    air = sheet.get("ankle", {})
    if not isinstance(air, dict) or set(air) - set(steps.ANKLE):
        raise ValueError(f"ankle: an object with {', '.join(steps.ANKLE)}")
    floor = steps.walk(
        moves, number(sheet.get("stance_m", 0.18), "stance_m", 0.05, 0.8),
        number(sheet.get("turn_out_deg", 4), "turn_out_deg", -20, 45), steps.ankles(air, "ankle"),
    )  # fmt: skip
    _standing(floor, stops)
    lead, apart = _leaders(sheet, start), sheet.get("legs_apart_m")
    return dict(
        bpm=float(bpm),
        beats=float(beats),
        origin=start,
        feet=dict(
            initial=floor.initial, swings=floor.swings, slides=floor.slides, loads=floor.loads, flats=floor.flats,
            level=floor.level, end_on_right=float(number(sheet.get("end_on_right", 0.5), "end_on_right", 0, 1)),
        ),
        hips=[
            dict(beat=r["beat"], height=who.stand + r["height_cm"] / 100, facing=r["facing"], tilt=r["tilt"],
                 pitch=r["pitch"], twist=r["twist"], how="pass")
            for r in _later(hips)
        ],
        chest=[
            dict(beat=r["beat"], yaw=r["yaw"] + PAIR * r["lean"], lean=r["lean"], pitch=-r["open"], spine=SPINE,
                 how=r["how"])
            for r in chest
        ],
        face=[dict(beat=r["beat"], yaw=r["yaw"], roll=r["roll"], pitch=r["pitch"], how=r["how"]) for r in face],
        arms=arms,
        stops=stops,
        lead=[[-1e5, lead[0][1]], *lead],
        head_ride=float(number(sheet.get("head_ride", 1.25), "head_ride", 0, 3)),
        face_held=_pairs(sheet, "face_held", start, end),
        legs_apart=float(number(apart, "legs_apart_m", -0.05, 0.05)) if apart is not None else None,
    )  # fmt: skip


def words():
    """Everything a sheet can say, with its defaults."""

    def plain(v):
        return "needed" if v is steps.inspect.Parameter.empty else v

    return dict(
        schema_version=SCHEMA,
        steps={name: {k: plain(v) for k, v in steps.options(name).items()} for name in steps.MOVES},
        hips={k: v[0] for k, v in TRACKS["hips"].items()},
        chest={k: v[0] for k, v in TRACKS["chest"].items()},
        face={k: v[0] for k, v in TRACKS["face"].items()},
        poses={name: pose.get("hand", "relaxed") for name, pose in poses.POSES.items()},
        hands=list(fingers.CURL),
        how=strokes.MANNER,
        options={k: list(v) for k, v in {**WAY, **POSE}.items()},
    )
