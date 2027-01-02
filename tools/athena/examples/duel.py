"""Two swords meet: both fighters run in, draw, cross blades at one point in one frame, and put the swords back."""

from athena import ActionScore, WeaponSpec


def build_score():
    score = ActionScore(duration_s=5.4, fps=60, bpm=130.0, title="duel")
    hero = score.add_actor("hero", height_m=1.64, origin_xy=(0.0, 2.55), yaw_deg=0.0)
    rival = score.add_actor("rival", height_m=1.60, origin_xy=(0.0, -2.55), yaw_deg=180.0)
    swords = (
        hero.add_weapon(WeaponSpec.katana("sword")),
        rival.add_weapon(WeaponSpec.katana("sword", length_m=0.86)),
    )

    for fighter in (hero, rival):
        fighter.burst_dash(start_s=0.20, distance_m=1.35, duration_s=0.38)
    hero.iai_draw_slash(impact_s=1.15, weapon=swords[0], cut_angle_deg=-22.0, hitstop_frames=2, zanshin_s=0.30)
    rival.iai_draw_slash(impact_s=1.15, weapon=swords[1], cut_angle_deg=-22.0, hitstop_frames=2, zanshin_s=0.30)
    score.add_blade_clash(
        "hero", "rival", clash_s=1.80, clash_point_m=(0.0, 0.0, 1.18), hitstop_frames=5, recoil_m=0.32
    )
    hero.chiburi_noto(start_s=3.20, duration_s=1.40, weapon=swords[0])
    rival.chiburi_noto(start_s=3.40, duration_s=1.40, weapon=swords[1])
    return score
