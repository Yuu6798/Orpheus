"""Fifteen seconds alone: a fall onto one fist, a dash, the draw, a run of cuts, a vanishing step, and the sword goes back."""

from athena import ActionScore, WeaponSpec


def build_score():
    score = ActionScore(duration_s=15.0, fps=60, bpm=130.0, title="landing and draw")
    hero = score.add_actor("hero", height_m=1.64, origin_xy=(0.0, 3.2))
    sword = hero.add_weapon(WeaponSpec.katana("sword"))

    # Out of the sky and onto the fist.
    hero.aerial_slam((0.0, 1.35), recover_end_s=2.90, drop_height_m=8.4, hitstop_frames=4)
    # Across the place, and a wide brake.
    hero.burst_dash(start_s=3.50, distance_m=3.2, duration_s=0.50)
    hero.slide_brake(start_s=4.14, skid_m=0.60, duration_s=0.26, turn_yaw_deg=-24.0)
    # The draw that is already a cut, and what follows from it.
    hero.iai_draw_slash(impact_s=5.00, weapon=sword, windup_s=0.40, cut_angle_deg=-26.0, hitstop_frames=5)
    hero.slash(impact_s=5.80, weapon=sword, cut_angle_deg=42.0, arc_deg=(76.0, -80.0), hitstop_frames=4)
    hero.slash(impact_s=6.50, weapon=sword, cut_angle_deg=-28.0, arc_deg=(-74.0, 78.0), step_m=0.20)
    # Gone, and behind the place where the enemy would stand.
    hero.blink_step(start_s=7.60, offset_xy_m=(0.5, -2.6), yaw_delta_deg=180.0)
    hero.slash(
        impact_s=8.15, weapon=sword, cut_angle_deg=80.0, arc_deg=(60.0, -80.0), step_m=0.32, hitstop_frames=5
    )
    hero.burst_dash(start_s=9.10, distance_m=1.8, duration_s=0.36)
    hero.slash(impact_s=10.00, weapon=sword, cut_angle_deg=12.0, arc_deg=(78.0, -84.0), two_handed=0.0, hitstop_frames=5,
               zanshin_s=0.80)  # fmt: skip
    hero.chiburi_noto(start_s=11.80, duration_s=2.00, weapon=sword)
    return score
