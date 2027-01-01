"""Fourteen seconds with a spear against one opponent. Every blow is placed so that it really arrives."""

from athena import ActionScore, WeaponSpec


def build_score():
    score = ActionScore(duration_s=14.5, fps=60, bpm=132.0, title="spear arena")
    hero = score.add_actor("hero", height_m=1.64, origin_xy=(0.0, 3.3))
    hero.add_weapon(WeaponSpec.spear("spear", grip_span_m=0.31, grip_span_range_m=(0.22, 0.40)))
    score.add_actor("dummy", height_m=1.66, origin_xy=(0.0, -0.3), yaw_deg=180.0)

    # Close in and sweep around with the whole body, twice and the other way.
    hero.burst_dash(start_s=0.15, distance_m=1.00, duration_s=0.36, anticipation_s=0.12)
    hero.polearm_sweep(
        impact_s=1.25, duration_s=0.56, spin_yaw_deg=360.0, cut_tilt_deg=6.0, step_m=0.70, hitstop_frames=4
    )
    score.add_causal_hit("hero", "dummy", impact_s=1.25, mode="stagger_slide", push_m=0.30, hitstop_frames=4)
    hero.polearm_sweep(
        impact_s=2.15, duration_s=0.50, spin_yaw_deg=-200.0, cut_tilt_deg=12.0, grip_mode="wide", step_m=0.30
    )
    score.add_causal_hit("hero", "dummy", impact_s=2.15, mode="stagger_slide", push_m=0.40, hitstop_frames=3)

    # Up, around with the spear above the head, and down in front of the opponent.
    hero.vault_hover_dive(takeoff_s=3.10, hover_start_s=3.45, dive_start_s=4.20, impact_s=4.50, apex_offset_xyz_m=(0.0, 0.2, 3.1),
                          target_xy_m=(0.0, -0.55), hitstop_frames=5, recover_s=0.80)  # fmt: skip
    score.add_causal_hit(
        "hero", "dummy", impact_s=4.50, mode="stagger_slide", push_m=0.34, hitstop_frames=5, cause="shock"
    )

    # Throw the spear, be somewhere else, and be back where it stands.
    hero.throw_weapon_anchor(
        throw_s=5.80, land_s=6.05, recall_s=7.40, anchor_id="left_pin", target_xyz_m=(-2.0, -1.6, 0.0)
    )
    hero.blink_step(start_s=6.35, offset_xy_m=(1.5, -1.2), yaw_delta_deg=-60.0)
    hero.blink_step(start_s=6.85, offset_xy_m=(-0.6, -1.3), yaw_delta_deg=-50.0)

    # Three anchors around the opponent, and the field between them goes off.
    hero.deploy_polygon_field(
        start_s=8.10, detonate_s=9.90, center_xy_m=(0.0, -1.40), radius_m=2.1, vertices=3, rotation_deg=195.0
    )
    score.add_causal_hit(
        "hero", "dummy", impact_s=9.90, mode="electric_convulse", push_m=0.06, hitstop_frames=6, cause="field"
    )

    # High up, take aim with a spear that has grown, and come down with it.
    hero.vault_hover_dive(takeoff_s=10.90, hover_start_s=11.40, dive_start_s=12.55, impact_s=12.90, apex_offset_xyz_m=(0.3, 1.6, 3.8),
                          target_xy_m=(0.0, -1.20), hover_mode="giant_javelin_aim", construct_scale=3.2, hitstop_frames=5,
                          recover_s=1.30)  # fmt: skip
    score.add_causal_hit(
        "hero", "dummy", impact_s=12.90, mode="crater_knockdown", push_m=0.95, hitstop_frames=5, cause="shock"
    )
    return score
