"""Random scores that somebody could have written. What does the engine make of them?

    python tests/random_scores.py --first 2401 --count 60            # every value is drawn, weapons fit the body
    python tests/random_scores.py --first 1401 --count 60 --plain    # only the times are drawn, the rest is default
    python tests/random_scores.py --first 3301 --count 60 --quick    # two to five blows, one right after the other

Prints one line of JSON per score and a summary at the end. These seeds are the ones in docs/evaluations.md.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from athena import ActionScore, WeaponSpec
from athena.api import build


class Dice:
    """Numbers from a seed, as plain Python values."""

    def __init__(self, seed):
        self.source = np.random.default_rng(seed)

    def __call__(self, low, high):
        return float(self.source.uniform(low, high))

    def whole(self, low, high):
        return int(self.source.integers(low, high))

    def one_of(self, *things):
        return self.source.choice(things).item()

    def often(self, share):
        return bool(self.source.random() < share)


def _sword(dice, hero, t):
    """Three to six actions with a sword, each as soon as the one before lets it."""
    length = dice(1.35, 1.85) * 0.5 * hero.height_m / 1.62
    hero.add_weapon(WeaponSpec.katana("sword", length_m=length, sori_m=dice.one_of(0, 0.015, 0.027)))
    drawn = False
    for _ in range(dice.whole(3, 7)):
        move = dice.one_of(*("dash slash slash blink slam noto" if drawn else "dash iai iai blink slam").split())
        t += dice(0.05, 0.6)
        if move == "dash":
            lasts = dice(0.3, 0.6)
            hero.burst_dash(
                start_s=t, distance_m=dice(0.8, 5), duration_s=lasts, lean_max_deg=dice(40, 66),
                direction_deg=None if dice.often(0.6) else dice(-180, 180),
            )  # fmt: skip
            t += 0.14 + lasts
            if dice.often(0.5):
                lasts = dice(0.18, 0.35)
                hero.slide_brake(start_s=t, skid_m=dice(0.3, 0.8), duration_s=lasts, turn_yaw_deg=dice(-60, 60))
                t += lasts + 0.1
        elif move == "iai":
            windup, stays = dice(0.3, 0.6), dice(0.2, 0.8)
            t += 1.4 * windup
            hero.iai_draw_slash(
                impact_s=t, windup_s=windup, cut_angle_deg=dice(-50, 8), arc_deg=(dice(-130, -95), dice(55, 95)),
                two_handed=dice.one_of(0, 1.0), zanshin_s=stays, hitstop_frames=dice.whole(0, 7),
            )  # fmt: skip
            t, drawn = t + 0.25 + stays, True
        elif move == "slash":
            windup, stays, way = dice(0.2, 0.42), dice(0.15, 0.7), dice.one_of(-1, 1)
            t += 1.35 * windup
            hero.slash(
                impact_s=t, windup_s=windup, cut_angle_deg=dice(-50, 88), arc_deg=(way * dice(50, 88), -way * dice(50, 88)),
                two_handed=dice.one_of(0, 0.5, 1.0), step_m=dice(-0.1, 0.5), zanshin_s=stays, hitstop_frames=dice.whole(0, 7),
            )  # fmt: skip
            t += 0.2 + stays
        elif move == "blink":
            hero.blink_step(
                start_s=t, offset_xy_m=(dice(-3, 3), dice(-3, 3)), yaw_delta_deg=dice(-180, 180), travel_s=dice(0.05, 0.12)
            )  # fmt: skip
            t += 0.35
        elif move == "slam" and not drawn:
            falls = dice(0.5, 1.1)
            hero.aerial_slam(
                (t + 0.2, t + 0.2 + falls), drop_height_m=dice(2, 10), landing=dice.one_of("three_point_fist_R", "crouch")
            )  # fmt: skip
            t += falls + 1.7
        elif move == "noto" and drawn:
            lasts = dice(0.9, 2)
            hero.chiburi_noto(start_s=t, duration_s=lasts)
            t, drawn = t + lasts, False
    return t


def _spear(dice, hero, t):
    """Two to four actions with a spear that fits the body."""
    size = hero.height_m / 1.62
    hero.add_weapon(
        WeaponSpec.spear(
            "spear", forward_length_m=dice(1.25, 1.65) * size, tail_length_m=0.5 * size, grip_span_m=0.33 * size,
            grip_span_range_m=(0.22 * size, 0.44 * size),
        )
    )  # fmt: skip
    for _ in range(dice.whole(2, 5)):
        move = dice.one_of("sweep", "sweep", "vault", "throw", "field", "dash")
        t += dice(0.1, 0.7)
        if move == "dash":
            lasts = dice(0.3, 0.6)
            hero.burst_dash(start_s=t, distance_m=dice(0.8, 4), duration_s=lasts)
            t += 0.2 + lasts
        elif move == "sweep":
            lasts = dice(0.42, 0.8)
            t += 0.65 * lasts + 0.12
            hero.polearm_sweep(
                impact_s=t, duration_s=lasts, spin_yaw_deg=dice.one_of(-1, 1) * dice.one_of(120, 180, 240, 360, 360, 720),
                cut_tilt_deg=dice(-22, 22), grip_mode=dice.one_of("extended", "wide"), step_m=dice(0, 0.45),
                hitstop_frames=dice.whole(0, 6),
            )  # fmt: skip
            t += 0.35 * lasts + 0.15
        elif move == "vault":
            up = t + 0.25
            there = up + dice(0.3, 0.5)
            down = there + dice(0.6, 1.2)
            hit = down + dice(0.26, 0.4)
            target, mode = (dice(-2, 2), dice(-3, 1)), dice.one_of("helicopter_spin", "giant_javelin_aim")
            hero.vault_hover_dive(
                up, there, down, hit, (dice(-0.6, 0.6), dice(-0.3, 1.5), dice(2, 4.5)), target, mode,
                dice(1, 3.5) if mode == "giant_javelin_aim" else 1.0,
            )  # fmt: skip
            t = hit + 1.0
        elif move == "throw":
            go = t + 0.35
            land, back = go + dice(0.2, 0.4), go + dice(0.9, 1.6)
            hero.throw_weapon_anchor(go, land, back, "pin", (dice(-3, 3), dice(-5, -2), 0.0), dice.often(0.7))
            t = back + 0.35
        else:
            corners = dice.whole(3, 6)
            start = t + 0.16
            bang = start + 0.2 + corners * dice(0.42, 0.6)
            hero.deploy_polygon_field(
                start, bang, (dice(-1, 1), dice(-3, 0)), dice(1.2, 2.5), corners, dice(-180, 180)
            )  # fmt: skip
            t = bang + 0.4
    return t


def drawn_score(seed):
    """Another body, place, frame rate and weapon every time, and values from most of what the actions allow."""
    dice = Dice(seed)
    score = ActionScore(duration_s=100, fps=dice.one_of(60, 60, 30, 24, 120), title=f"random {seed}")
    hero = score.add_actor(
        "hero", height_m=dice(1.25, 1.95), origin_xy=(dice(-2, 2), dice(-2, 2)), yaw_deg=dice(-180, 180)
    )
    end = (_sword if dice.often(0.55) else _spear)(dice, hero, 0.1)
    score.duration_s = round(end + 0.6, 2)
    return score


def plain_score(seed):
    """What somebody writes who has just read the list of actions: times and places, and no other value."""
    dice = Dice(seed)
    score = ActionScore(duration_s=100, title=f"plain {seed}")
    hero = score.add_actor("hero", height_m=dice(1.4, 1.9))
    t, drawn = 0.3, False
    if dice.often(0.5):
        hero.add_weapon(WeaponSpec.katana("sword"))
        for _ in range(dice.whole(4, 7)):
            move = dice.one_of(*("slash slash dash blink noto" if drawn else "iai iai dash blink slam").split())
            t += dice(0.15, 0.5)
            if move == "iai":
                hero.iai_draw_slash(impact_s=t + 0.5)
                t, drawn = t + 1.1, True
            elif move == "slash":
                hero.slash(impact_s=t + 0.4, **({"arc_deg": (75.0, -75.0)} if dice.often(0.5) else {}))
                t += 0.9
            elif move == "noto":
                hero.chiburi_noto(start_s=t)
                t, drawn = t + hero.events[-1]["duration_s"], False
            elif move == "slam":
                hero.aerial_slam((t + 0.2, t + 1.0))
                t += 2.4
            elif move == "blink":
                hero.blink_step(start_s=t, offset_xy_m=(dice(-2, 2), dice(-2, 2)))
                t += 0.5
            else:
                hero.burst_dash(start_s=t, distance_m=dice(1.5, 4), duration_s=0.45)
                t += 0.7
    else:
        hero.add_weapon(WeaponSpec.spear("spear"))
        for _ in range(dice.whole(3, 6)):
            move = dice.one_of("sweep", "sweep", "dash", "throw", "field", "vault")
            t += dice(0.15, 0.5)
            if move == "sweep":
                hero.polearm_sweep(impact_s=t + 0.5)
                t += 0.9
            elif move == "dash":
                hero.burst_dash(start_s=t, distance_m=dice(1.5, 4), duration_s=0.45)
                t += 0.7
            elif move == "throw":
                hero.throw_weapon_anchor(t + 0.4, t + 0.7, t + 1.6, "pin", (dice(-2, 2), dice(-5, -3.0), 0.0))
                t += 2.1
            elif move == "field":
                hero.deploy_polygon_field(t + 0.3, t + 2.6, (0.0, -1.5), 1.8)
                t += 3.0
            else:
                hero.vault_hover_dive(t + 0.3, t + 0.7, t + 1.4, t + 1.72, (0.0, 0.0, 3.0), (0.0, -2.2))
                t += 2.9
    score.duration_s = round(t + 0.6, 2)
    return score


def quick_score(seed):
    """Blows that leave each other little time: cuts 0.3 to 0.6 s apart, or sweeps of a spear without a rest."""
    dice = Dice(seed)
    score = ActionScore(duration_s=100, title=f"quick {seed}")
    hero = score.add_actor("hero", height_m=dice(1.45, 1.9))
    size = hero.height_m / 1.62
    if dice.often(0.65):
        hero.add_weapon(WeaponSpec.katana("sword", length_m=0.75 * size))
        t, way = 0.6, 1
        hero.iai_draw_slash(impact_s=t, hitstop_frames=dice.whole(0, 6))
        for _ in range(dice.whole(2, 5)):
            t += dice(0.3, 0.6)
            way = -way if dice.often(0.7) else way
            arc = (-72.0 * way, 76.0 * way) if dice.often(0.5) else (way * dice(-88, -50), way * dice(50, 88))
            hero.slash(
                impact_s=t, arc_deg=arc, cut_angle_deg=dice(-40, 80), hitstop_frames=dice.whole(0, 6),
                two_handed=dice.one_of(0, 1.0), step_m=dice(0, 0.4),
            )  # fmt: skip
        if dice.often(0.5):
            hero.chiburi_noto(start_s=t + 0.3)
        t += 1.5
    else:
        hero.add_weapon(
            WeaponSpec.spear(
                "spear", forward_length_m=1.45 * size, tail_length_m=0.5 * size, grip_span_m=0.33 * size,
                grip_span_range_m=(0.22 * size, 0.44 * size),
            )
        )  # fmt: skip
        t = 0.7
        for _ in range(dice.whole(2, 5)):
            lasts = dice(0.4, 0.6)
            hero.polearm_sweep(
                impact_s=t, duration_s=lasts, spin_yaw_deg=dice.one_of(-360, 360, 180, -180), step_m=dice(0, 0.35),
                cut_tilt_deg=dice(-15, 15), hitstop_frames=dice.whole(0, 6),
            )  # fmt: skip
            t += lasts + dice(0.1, 0.3)
        t += 0.5
    score.duration_s = round(t + 0.3, 2)
    return score


def tried(score, fit_weapons=False):
    """What came out: the gates that failed, or the reason why it cannot be done."""
    hero = score.actors[0]
    row = dict(title=score.title, height_m=round(hero.height_m, 2), actions=[e["kind"] for e in hero.events])
    with tempfile.TemporaryDirectory() as scratch:
        try:
            return row | dict(failed=build(score, Path(scratch) / "take", fit_weapons=fit_weapons)["failed"])
        except ValueError as error:
            return row | dict(refused=str(error))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--first", type=int, default=2401)
    cli.add_argument("--count", type=int, default=60)
    which = cli.add_mutually_exclusive_group()
    which.add_argument("--plain", dest="score", action="store_const", const=plain_score, default=drawn_score)
    which.add_argument("--quick", dest="score", action="store_const", const=quick_score)
    cli.add_argument("--fit-weapons", action="store_true")
    chosen = cli.parse_args()
    rows = []
    for seed in range(chosen.first, chosen.first + chosen.count):
        rows.append(tried(chosen.score(seed), chosen.fit_weapons))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    passed, refused = sum(r.get("failed") == [] for r in rows), sum("refused" in r for r in rows)
    print(json.dumps(dict(scores=len(rows), passed=passed, refused=refused, failed=len(rows) - passed - refused)))


if __name__ == "__main__":
    main()
