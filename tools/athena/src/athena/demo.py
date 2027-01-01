"""Six seconds of sword work: a dash, a brake, the draw that is already a cut, a second cut, and the sword goes back."""

from .score import ActionScore
from .weapons import WeaponSpec


def build_score():
    score = ActionScore(duration_s=6.0, fps=60, bpm=130.0, title="demo")
    hero = score.add_actor("hero", origin_xy=(0.0, 1.8))
    sword = hero.add_weapon(WeaponSpec.katana("sword"))
    hero.burst_dash(start_s=0.30, distance_m=2.2, duration_s=0.42)
    hero.slide_brake(start_s=0.86, skid_m=0.50, duration_s=0.24, turn_yaw_deg=-20.0)
    hero.iai_draw_slash(impact_s=1.80, weapon=sword, cut_angle_deg=-24.0)
    hero.slash(impact_s=2.60, weapon=sword, cut_angle_deg=38.0, arc_deg=(76.0, -78.0))
    hero.chiburi_noto(start_s=3.80, duration_s=1.50, weapon=sword)
    return score
