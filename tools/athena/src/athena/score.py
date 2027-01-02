"""The score of an action: who stands where, what happens at which second. Nothing is calculated here."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .weapons import WeaponSpec

SPEC = "athena-spec/0.2"
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
MAX_SECONDS, MAX_FRAMES, MAX_ACTORS = 120.0, 7200, 8
TIME, WAY, TURN = (0.0, MAX_SECONDS), (-60.0, 60.0), (-1080.0, 1080.0)
STOP = ("frames", 0, 15)
LANDINGS = ("three_point_fist_R", "crouch")
HOVERS = ("helicopter_spin", "giant_javelin_aim")
REACTIONS = ("stagger_slide", "electric_convulse", "crater_knockdown")
CAUSES = ("weapon", "field", "shock")

# kind -> field -> what it may hold: (low, high) for a number, ("frames", low, high) for a whole number,
# a list of pairs for a row of numbers, a tuple of texts for a choice, or a type.
EVENTS = {
    "burst_dash": dict(
        start_s=TIME, distance_m=(0.1, 30.0), duration_s=(0.12, 5.0), direction_deg=(*TURN, None),
        lean_max_deg=(0.0, 75.0), anticipation_s=(0.06, 1.0),
    ),
    "blink_step": dict(
        start_s=TIME, offset_xy_m=[WAY, WAY], travel_s=(0.03, 1.0), coil_s=(0.03, 1.0), yaw_delta_deg=TURN
    ),
    "slide_brake": dict(start_s=TIME, skid_m=(0.05, 5.0), duration_s=(0.1, 2.0), turn_yaw_deg=(-120.0, 120.0)),
    "aerial_slam": dict(
        start_s=TIME, impact_s=TIME, recover_end_s=TIME, drop_height_m=(0.5, 60.0), hang_ratio=(0.1, 0.9),
        accel_power=(1.5, 8.0), landing=LANDINGS, hitstop_frames=STOP, compression_m=(0.0, 0.3),
    ),
    "vault_hover_dive": dict(
        start_s=TIME, hover_start_s=TIME, dive_start_s=TIME, impact_s=TIME, recover_end_s=TIME,
        apex_offset_xyz_m=[WAY, WAY, (0.3, 60.0)], target_xy_m=[WAY, WAY], hover_mode=HOVERS,
        construct_scale=(1.0, 8.0), hitstop_frames=STOP,
    ),
    "iai_draw_slash": dict(
        impact_s=TIME, weapon=str, windup_s=(0.2, 3.0), cut_angle_deg=(-60.0, 10.0), arc_deg=[(-150.0, 0.0), (0.0, 150.0)],
        two_handed=(0.0, 1.0), hitstop_frames=STOP, zanshin_s=(0.1, 10.0),
    ),
    "slash": dict(
        impact_s=TIME, weapon=str, windup_s=(0.15, 3.0), cut_angle_deg=(-90.0, 90.0),
        arc_deg=[(-170.0, 170.0), (-170.0, 170.0)], two_handed=(0.0, 1.0), step_m=(-1.0, 1.5), hitstop_frames=STOP,
        zanshin_s=(0.1, 10.0),
    ),
    "chiburi_noto": dict(start_s=TIME, duration_s=(0.7, 20.0), weapon=str),
    "polearm_sweep": dict(
        impact_s=TIME, duration_s=(0.3, 5.0), spin_yaw_deg=TURN, cut_tilt_deg=(-60.0, 60.0),
        grip_mode=("extended", "wide"), step_m=(-1.0, 1.5), hitstop_frames=STOP,
    ),
    "throw_weapon_anchor": dict(
        throw_s=TIME, land_s=TIME, recall_s=TIME, anchor_id=str, target_xyz_m=[WAY, WAY, (-1.0, 20.0)],
        warp_to_weapon=bool,
    ),
    "deploy_polygon_field": dict(
        start_s=TIME, detonate_s=TIME, center_xy_m=[WAY, WAY], radius_m=(0.3, 20.0), vertices=("frames", 3, 12),
        rotation_deg=TURN,
    ),
}  # fmt: skip
CLASH = dict(
    actor_a=str, actor_b=str, clash_s=TIME, clash_point_m=[WAY, WAY, (0.2, 3.0)], hitstop_frames=STOP,
    recoil_m=(0.0, 3.0),
)  # fmt: skip
HIT = dict(
    attacker=str, victim=str, impact_s=TIME, mode=REACTIONS, push_m=(0.0, 5.0), hitstop_frames=STOP,
    direction_xy=[WAY, WAY, None], cause=CAUSES,
)  # fmt: skip
ACTOR = ("name", "bind", "height_m", "origin_xy", "yaw_deg", "weapon", "events")
TOP = ("schema_version", "accepted", "title", "duration_s", "fps", "bpm", "actors", "clashes", "hits")


def number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{label} must be a number from {low:g} to {high:g}, not {value!r}")
    return float(value)


def _value(value, rule, label):
    if rule is bool or rule is str:
        if type(value) is not rule or value == "" or (rule is str and len(value) > 80):
            raise ValueError(f"{label} must be {'true or false' if rule is bool else 'a short text'}")
        return value
    if isinstance(rule, list):
        optional, rule = rule[-1] is None, [r for r in rule if r is not None]
        if value is None and optional:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != len(rule):
            raise ValueError(f"{label} needs {len(rule)} numbers")
        return [_value(v, r, f"{label}[{i}]") for i, (v, r) in enumerate(zip(value, rule, strict=True))]
    if rule[0] == "frames":
        if type(value) is not int or not rule[1] <= value <= rule[2]:
            raise ValueError(f"{label} must be a whole number from {rule[1]} to {rule[2]}")
        return value
    if isinstance(rule[0], str):
        if value not in rule:
            raise ValueError(f"{label} must be one of {', '.join(rule)}, not {value!r}")
        return value
    if value is None and len(rule) == 3:
        return None
    return number(value, rule[0], rule[1], label)


def checked(data, rules, label):
    """The same mapping with plain numbers. Everything has to be there and nothing else."""
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object")
    if data.keys() != rules.keys():
        missing, extra = sorted(rules.keys() - data.keys()), sorted(data.keys() - rules.keys())
        raise ValueError(f"{label}: missing {missing}, unknown {extra}")
    return {k: _value(data[k], rules[k], f"{label}.{k}") for k in rules}


def _name(weapon):
    return weapon.name if isinstance(weapon, WeaponSpec) else weapon


@dataclass
class ActorTrack:
    """One fighter. Every call adds an action and returns the same track."""

    name: str
    bind_path: str | None = None
    height_m: float = 1.62
    origin_xy: tuple[float, float] = (0.0, 0.0)
    yaw_deg: float = 0.0
    weapon: WeaponSpec | None = None
    events: list = field(default_factory=list)

    def add_weapon(self, spec):
        if self.weapon is not None:
            raise ValueError(f"{self.name} already carries a weapon")
        self.weapon = spec
        return spec

    def _add(self, kind, **data):
        self.events.append({"kind": kind, **checked(data, EVENTS[kind], kind)})
        return self

    def burst_dash(
        self, start_s, distance_m, duration_s=0.44, direction_deg=None, lean_max_deg=62.0, anticipation_s=0.14
    ):
        """Kick off from the rear foot and run. `direction_deg` is a heading like `yaw_deg`, None goes straight on."""
        return self._add(
            "burst_dash", start_s=start_s, distance_m=distance_m, duration_s=duration_s, direction_deg=direction_deg,
            lean_max_deg=lean_max_deg, anticipation_s=anticipation_s,
        )  # fmt: skip

    def blink_step(self, start_s, offset_xy_m, travel_s=0.08, coil_s=0.09, yaw_delta_deg=0.0):
        """Crouch for a moment and be somewhere else."""
        return self._add(
            "blink_step", start_s=start_s, offset_xy_m=offset_xy_m, travel_s=travel_s, coil_s=coil_s,
            yaw_delta_deg=yaw_delta_deg,
        )  # fmt: skip

    def slide_brake(self, start_s, skid_m=0.55, duration_s=0.22, turn_yaw_deg=-34.0):
        """Brake on both edges. A dash that ends here keeps its speed up to this second."""
        return self._add(
            "slide_brake", start_s=start_s, skid_m=skid_m, duration_s=duration_s, turn_yaw_deg=turn_yaw_deg
        )

    def aerial_slam(
        self, window_s, recover_end_s=None, drop_height_m=8.4, hang_ratio=0.65, accel_power=3.8,
        landing="three_point_fist_R", hitstop_frames=3, compression_m=0.17,
    ):  # fmt: skip
        """Hang in the air, fall faster and faster, and land on two feet and a fist."""
        return self._add(
            "aerial_slam", start_s=window_s[0], impact_s=window_s[1],
            recover_end_s=window_s[1] + 1.45 if recover_end_s is None else recover_end_s, drop_height_m=drop_height_m,
            hang_ratio=hang_ratio, accel_power=accel_power, landing=landing, hitstop_frames=hitstop_frames,
            compression_m=compression_m,
        )  # fmt: skip

    def vault_hover_dive(
        self, takeoff_s, hover_start_s, dive_start_s, impact_s, apex_offset_xyz_m, target_xy_m,
        hover_mode="helicopter_spin", construct_scale=1.0, hitstop_frames=4, recover_s=0.95,
    ):  # fmt: skip
        """Jump, stay in the air, and come down spear first. `target_xy_m` is where the tip strikes the ground."""
        return self._add(
            "vault_hover_dive", start_s=takeoff_s, hover_start_s=hover_start_s, dive_start_s=dive_start_s,
            impact_s=impact_s, recover_end_s=impact_s + recover_s, apex_offset_xyz_m=apex_offset_xyz_m,
            target_xy_m=target_xy_m, hover_mode=hover_mode, construct_scale=construct_scale,
            hitstop_frames=hitstop_frames,
        )  # fmt: skip

    def iai_draw_slash(
        self, impact_s, weapon="sword", windup_s=0.34, cut_angle_deg=-24.0, arc_deg=(-118.0, 74.0), two_handed=1.0,
        hitstop_frames=4, zanshin_s=0.45,
    ):  # fmt: skip
        """Draw and cut in one, from the left hip to the right. Such a cut rises or stays level.

        `two_handed` from 0.5 on brings the sword back in front of the body sooner, where the left hand can join.
        """
        return self._add(
            "iai_draw_slash", impact_s=impact_s, weapon=_name(weapon), windup_s=windup_s, cut_angle_deg=cut_angle_deg,
            arc_deg=arc_deg, two_handed=two_handed, hitstop_frames=hitstop_frames, zanshin_s=zanshin_s,
        )  # fmt: skip

    def slash(
        self, impact_s, weapon="sword", windup_s=0.26, cut_angle_deg=28.0, arc_deg=(72.0, -76.0), two_handed=1.0,
        step_m=0.28, hitstop_frames=3, zanshin_s=0.36,
    ):  # fmt: skip
        """Cut from arc_deg[0] to arc_deg[1]: negative on the left, positive on the right, 0 straight ahead.

        `cut_angle_deg` is how steeply the blade comes down on its way: 90 straight down, 0 level, below 0 it rises.
        """
        return self._add(
            "slash", impact_s=impact_s, weapon=_name(weapon), windup_s=windup_s, cut_angle_deg=cut_angle_deg,
            arc_deg=arc_deg, two_handed=two_handed, step_m=step_m, hitstop_frames=hitstop_frames, zanshin_s=zanshin_s,
        )  # fmt: skip

    def chiburi_noto(self, start_s, duration_s=1.15, weapon="sword"):
        """Shake the blade off and put it back."""
        return self._add("chiburi_noto", start_s=start_s, duration_s=duration_s, weapon=_name(weapon))

    def polearm_sweep(
        self, impact_s, duration_s=0.52, spin_yaw_deg=360.0, cut_tilt_deg=8.0, grip_mode="extended", step_m=0.35,
        hitstop_frames=3,
    ):  # fmt: skip
        """Swing the spear around. From 270 degrees on the whole body turns with it. Positive turns to the left."""
        return self._add(
            "polearm_sweep", impact_s=impact_s, duration_s=duration_s, spin_yaw_deg=spin_yaw_deg,
            cut_tilt_deg=cut_tilt_deg, grip_mode=grip_mode, step_m=step_m, hitstop_frames=hitstop_frames,
        )  # fmt: skip

    def throw_weapon_anchor(self, throw_s, land_s, recall_s, anchor_id, target_xyz_m, warp_to_weapon=True):
        """Throw the weapon into the ground, be there at `recall_s` and take it back."""
        return self._add(
            "throw_weapon_anchor", throw_s=throw_s, land_s=land_s, recall_s=recall_s, anchor_id=anchor_id,
            target_xyz_m=target_xyz_m, warp_to_weapon=warp_to_weapon,
        )  # fmt: skip

    def deploy_polygon_field(self, start_s, detonate_s, center_xy_m, radius_m=2.15, vertices=3, rotation_deg=210.0):
        """Plant an anchor at every corner around a centre, and discharge the field between them."""
        return self._add(
            "deploy_polygon_field", start_s=start_s, detonate_s=detonate_s, center_xy_m=center_xy_m, radius_m=radius_m,
            vertices=vertices, rotation_deg=rotation_deg,
        )  # fmt: skip

    def record(self):
        return dict(
            name=self.name, bind=self.bind_path, height_m=self.height_m, origin_xy=list(self.origin_xy),
            yaw_deg=self.yaw_deg, weapon=self.weapon.record() if self.weapon else None, events=self.events,
        )  # fmt: skip


@dataclass
class ActionScore:
    duration_s: float = 6.0
    fps: int = 60
    bpm: float = 130.0
    title: str = "action"
    actors: list = field(default_factory=list)
    clashes: list = field(default_factory=list)
    hits: list = field(default_factory=list)

    def add_actor(self, name="hero", bind_path=None, height_m=1.62, origin_xy=(0.0, 0.0), yaw_deg=0.0):
        """`yaw_deg` 0 looks along -Y, 90 along +X. `bind_path` is the skeleton of a finished character."""
        track = ActorTrack(name, bind_path, height_m, (float(origin_xy[0]), float(origin_xy[1])), float(yaw_deg))
        self.actors.append(track)
        return track

    def add_blade_clash(self, actor_a, actor_b, clash_s, clash_point_m, hitstop_frames=5, recoil_m=0.24):
        """Both blades meet at one point in one frame, lock, and throw both fighters back."""
        data = dict(
            actor_a=actor_a, actor_b=actor_b, clash_s=clash_s, clash_point_m=clash_point_m,
            hitstop_frames=hitstop_frames, recoil_m=recoil_m,
        )  # fmt: skip
        self.clashes.append(checked(data, CLASH, "blade_clash"))
        return self

    def add_causal_hit(
        self, attacker, victim, impact_s, mode="stagger_slide", push_m=0.48, hitstop_frames=4, direction_xy=None,
        cause="weapon",
    ):  # fmt: skip
        """The victim reacts in the frame of the hit. `cause` says what has to arrive then: the weapon itself, a
        polygon field that goes off around the victim, or the shock of a landing nearby. `verify` measures it."""
        data = dict(
            attacker=attacker, victim=victim, impact_s=impact_s, mode=mode, push_m=push_m,
            hitstop_frames=hitstop_frames, direction_xy=direction_xy, cause=cause,
        )  # fmt: skip
        self.hits.append(checked(data, HIT, "causal_hit"))
        return self

    def to_spec_dict(self):
        return dict(
            schema_version=SPEC, accepted=False, title=self.title, duration_s=float(self.duration_s), fps=self.fps,
            bpm=float(self.bpm), actors=[a.record() for a in self.actors], clashes=self.clashes, hits=self.hits,
        )  # fmt: skip

    @classmethod
    def from_spec_dict(cls, data):
        if not isinstance(data, dict) or data.get("schema_version") != SPEC or data.get("accepted") is not False:
            raise ValueError(f'expected "schema_version": "{SPEC}" and "accepted": false')
        if set(data) != set(TOP):
            raise ValueError(f"the score needs exactly {list(TOP)}")
        score = cls(data["duration_s"], data["fps"], data["bpm"], data["title"])
        for entry in data["actors"]:
            if not isinstance(entry, dict) or set(entry) != set(ACTOR):
                raise ValueError(f"an actor needs exactly {list(ACTOR)}")
            track = score.add_actor(
                entry["name"], entry["bind"], entry["height_m"], entry["origin_xy"], entry["yaw_deg"]
            )
            if entry["weapon"] is not None:
                track.add_weapon(WeaponSpec.from_dict(entry["weapon"]))
            for event in entry["events"]:
                kind = event.get("kind") if isinstance(event, dict) else None
                if kind not in EVENTS:
                    raise ValueError(f"unknown action {kind!r}")
                track._add(kind, **{k: v for k, v in event.items() if k != "kind"})
        score.clashes = [checked(c, CLASH, "blade_clash") for c in data["clashes"]]
        score.hits = [checked(h, HIT, "causal_hit") for h in data["hits"]]
        return score.check()

    @property
    def frames(self):
        return round(self.duration_s * self.fps)

    def check(self):
        number(self.duration_s, 0.1, MAX_SECONDS, "duration_s")
        number(self.bpm, 20, 400, "bpm")
        if type(self.fps) is not int or not 24 <= self.fps <= 240:
            raise ValueError("fps must be a whole number from 24 to 240")
        if not isinstance(self.title, str) or not 0 < len(self.title) <= 120:
            raise ValueError("title must have 1 to 120 characters")
        if not 6 <= self.frames <= MAX_FRAMES:
            raise ValueError(f"a take has 6 to {MAX_FRAMES} frames")
        names = [a.name for a in self.actors]
        if not 1 <= len(names) <= MAX_ACTORS or len(set(names)) != len(names):
            raise ValueError(f"expected 1 to {MAX_ACTORS} actors with different names")
        for actor in self.actors:
            if not isinstance(actor.name, str) or not NAME.fullmatch(actor.name):
                raise ValueError("an actor is named with lower case letters, digits and _, beginning with a letter")
            number(actor.height_m, 0.6, 3.0, f"{actor.name}.height_m")
            number(actor.yaw_deg, *TURN, f"{actor.name}.yaw_deg")
            for v in actor.origin_xy:
                number(v, *WAY, f"{actor.name}.origin_xy")
            self._check_times(actor)
            self._check_weapons(actor)
        for entry in self.clashes:
            self._check_pair(entry, ("actor_a", "actor_b"), names)
            self._check_end("blade_clash", entry["clash_s"])
        for entry in self.hits:
            self._check_pair(entry, ("attacker", "victim"), names)
            self._check_end("causal_hit", entry["impact_s"])
        return self

    def _check_end(self, label, second):
        if round(second * self.fps) >= self.frames:
            raise ValueError(
                f"{label} at {second:g} s runs past the end of the take, its last frame is {self.frames - 1}"
            )

    def _check_times(self, actor):
        for event in actor.events:
            kind, order = event["kind"], ORDER.get(event["kind"], ())
            for before, after in zip(order, order[1:], strict=False):
                if event[after] - event[before] < APART_S - 1e-9:
                    raise ValueError(
                        f"{actor.name}: {kind} needs {after} at least {APART_S} s after {before}, "
                        f"not {event[after]:g} after {event[before]:g}"
                    )
            # Only the way back onto the feet may be cut off by the end of the take.
            moments = (v for k, v in event.items() if k.endswith("_s") and not k.startswith((*SPANS, "recover")))
            self._check_end(f"{actor.name}: {kind}", max(moments))

    def _check_weapons(self, actor):
        for event in actor.events:
            kind, weapon = event["kind"], actor.weapon
            if "weapon" in event and (weapon is None or weapon.kind != "katana" or event["weapon"] != weapon.name):
                raise ValueError(f"{actor.name}: {kind} needs the sword it names, and the actor has to carry it")
            if kind in SPEAR_ONLY and (weapon is None or weapon.kind != "spear"):
                raise ValueError(f"{actor.name}: {kind} needs a spear")

    @staticmethod
    def _check_pair(entry, keys, names):
        if entry[keys[0]] == entry[keys[1]] or any(entry[k] not in names for k in keys):
            raise ValueError(f"{keys[0]} and {keys[1]} must be two different actors of the score")

    def compile(self, out_dir, **options):
        """Calculate everything and write the take. The same as `athena build`."""
        from .api import build

        return build(self, out_dir, **options)


SPANS = ("duration", "anticipation", "travel", "coil", "windup", "zanshin")
# What has to happen one after the other, and how far apart at least.
ORDER = {
    "aerial_slam": ("start_s", "impact_s", "recover_end_s"),
    "vault_hover_dive": ("start_s", "hover_start_s", "dive_start_s", "impact_s", "recover_end_s"),
    "throw_weapon_anchor": ("throw_s", "land_s", "recall_s"),
    "deploy_polygon_field": ("start_s", "detonate_s"),
}
APART_S = 0.1
SPEAR_ONLY = ("vault_hover_dive", "polearm_sweep", "throw_weapon_anchor", "deploy_polygon_field")


def load_score(path):
    """A recipe in Python (it is executed) or a score in JSON."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        from .contract import read

        return ActionScore.from_spec_dict(read(path))
    if path.suffix.lower() != ".py":
        raise ValueError("expected a recipe .py or a score .json")
    scope: dict[str, Any] = {"__name__": "athena_recipe", "__file__": str(path)}
    exec(compile(path.read_text("utf-8-sig"), str(path), "exec"), scope)
    score = scope["build_score"]() if callable(scope.get("build_score")) else scope.get("SCORE")
    if not isinstance(score, ActionScore):
        raise ValueError(f"{path.name} must define build_score() or SCORE and give an ActionScore")
    # A recipe and its frozen JSON have to mean the same, down to the last number.
    return ActionScore.from_spec_dict(json.loads(json.dumps(score.check().to_spec_dict(), allow_nan=False)))
