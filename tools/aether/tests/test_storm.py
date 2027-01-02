"""Pure-CPU unit, parity, and end-to-end determinism tests for `aether.storm` (zero skips)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from aether import api, cli
from aether.storm import (
    SHADER_SOURCES,
    CharacterPalette,
    CharacterRig,
    CueTable,
    Line,
    NunoSolver,
    StormCamera,
    StormWind,
    assemble_shader,
    build_stage_v2,
    columns_from_cues,
    eval_bolt_diffuse,
    fit_kaku,
    make_demo_storm_spec,
    pack,
    render_sound,
    shifted,
    synthesize_canopy_v2,
    synthesize_sky_dome_v2,
    synthesize_wet_stone_v2,
    verify_cloth_provenance,
    verify_sound_provenance,
    waves_from_cues,
    write_cloth_npz,
    write_sound_bundle,
)


def test_cues_relative_timing_beat_snap_heard_thinning_and_causality_shift() -> None:
    doc = {
        "schema": "cues/0.1",
        "fps": 60,
        "duration_s": 2.0,
        "beats_s": [0.50, 1.00, 1.50],
        "cues": [
            {
                "id": "strike",
                "kind": "bolt",
                "time_s": 0.47,
                "snap_beat": True,
                "life_s": 0.4,
                "strength": 1.4,
                "from_m": [0.0, 2.0, 10.0],
                "to_m": [0.0, 1.5, 0.0],
                "wave_m": 0.12,
                "shake_deg": 0.6,
            },
            {
                "id": "splash",
                "kind": "landing",
                "after": "strike",
                "dt_s": 0.08,
                "life_s": 0.8,
                "strength": 1.1,
                "origin_m": [0.0, 1.5, 0.0],
            },
            {
                "id": "pillar",
                "kind": "column",
                "after": "splash",
                "dt_s": 0.04,
                "life_s": 0.5,
                "strength": 1.0,
                "origin_m": [0.0, 1.5, 0.0],
                "radius_m": 0.8,
            },
            {
                "id": "barrage",
                "kind": "storm",
                "time_s": 1.0,
                "life_s": 0.6,
                "area_m": [-5.0, 5.0, 3.0, 9.0],
                "gap_s": [0.08, 0.11],
                "aside_m": 1.2,
                "heard_s": [[1.25, 0.9]],
                "rumble": 0.1,
                "cracks": 2,
            },
        ],
    }
    t0 = CueTable(doc)
    by_id = {q["id"]: q for q in t0.cues}
    assert by_id["strike"]["time_s"] == pytest.approx(0.50)
    assert by_id["splash"]["time_s"] == pytest.approx(0.58)
    assert by_id["pillar"]["time_s"] == pytest.approx(0.62)

    storm_bolts = [q for q in t0.cues if str(q["id"]).startswith("barrage.")]
    assert len(storm_bolts) >= 3
    assert all(int(q["cracks"]) == 2 for q in storm_bolts)
    voiced = [q for q in storm_bolts if float(q.get("voice", 0.0)) > 0.0]
    assert len(voiced) == 1
    assert voiced[0]["voice_at"] == pytest.approx(1.25)
    assert all(abs(float(q["to_m"][0])) >= 1.2 for q in storm_bolts)

    t_shifted = shifted(t0, "strike", dt=0.100)
    by_id_s = {q["id"]: q for q in t_shifted.cues}
    assert by_id_s["strike"]["time_s"] == pytest.approx(0.60)
    assert by_id_s["splash"]["time_s"] == pytest.approx(0.68)
    assert by_id_s["pillar"]["time_s"] == pytest.approx(0.72)

    assert t0.flash(0.52) == pytest.approx(t_shifted.flash(0.62), rel=1e-6)
    assert np.allclose(waves_from_cues(t0, 0.70), waves_from_cues(t_shifted, 0.80), atol=1e-9)
    assert len(columns_from_cues(t0, 0.65)) == len(columns_from_cues(t_shifted, 0.75)) == 1
    pts_test = np.array([[0.5, 1.5, 0.5]])
    pure_gust_cfg = {"base": [0.0, 0.0, 0.0], "idle": 0.0, "gust": 0.0}
    w_diff = StormWind(t0, pure_gust_cfg).at(pts_test, 0.64)
    ws_diff = StormWind(t_shifted, pure_gust_cfg).at(pts_test, 0.74)
    assert np.allclose(w_diff, ws_diff, rtol=1e-9, atol=1e-9)
    assert float(np.linalg.norm(w_diff)) > 1.0


def test_cues_strict_validation_rejects_typos_cycles_and_bad_anchors() -> None:
    base = {"schema": "cues/0.1", "duration_s": 1.0}
    with pytest.raises(ValueError, match="未知の鍵"):
        CueTable(
            {
                **base,
                "cues": [
                    {
                        "id": "a",
                        "kind": "bolt",
                        "time_s": 0.1,
                        "from_m": [0, 0, 5],
                        "to_m": [0, 0, 0],
                        "strenght": 2.0,
                    }
                ],
            }
        )
    with pytest.raises(ValueError, match="循環"):
        CueTable(
            {
                **base,
                "cues": [
                    {"id": "a", "kind": "calm", "after": "b", "dt_s": 0.1},
                    {"id": "b", "kind": "calm", "after": "a", "dt_s": 0.1},
                ],
            }
        )
    with pytest.raises(ValueError, match="anchor"):
        CueTable({**base, "cues": [{"id": "a", "kind": "burst", "time_s": 0.1, "origin_m": "right_hand"}]})


def test_cues_sha256_provenance_guards_cloth_and_sound(tmp_path: Path) -> None:
    cues_doc = {
        "schema": "cues/0.1",
        "duration_s": 0.8,
        "cues": [
            {"id": "b0", "kind": "bolt", "time_s": 0.2, "life_s": 0.3, "from_m": [0, 1, 8], "to_m": [0, 1, 0]}
        ],
    }
    cam_doc = {
        "schema": "camera/0.1",
        "shots": [{"t0": 0.0, "t1": 0.8, "rows": [[0.0, 0.0, -4.0, 1.4, 0.0, 1.0, 1.2, 45.0, 0.0, 5.0, 2.8]]}],
    }
    table = CueTable(cues_doc)
    cam = StormCamera(cam_doc, table=table)
    cloth_file = write_cloth_npz(
        tmp_path / "cloth.npz",
        np.array([0, 1], dtype="i4"),
        np.zeros((4, 2, 3), dtype="f4"),
        np.tile([0.0, 0.0, 1.0], (4, 2, 1)).astype("f4"),
        [0.0, 0.1, 0.2, 0.3],
        cues_sha256=table.sha256,
    )
    sound_dir = tmp_path / "sound"
    write_sound_bundle(sound_dir, table, cam)
    assert verify_cloth_provenance(cloth_file, table)["P"].shape == (4, 2, 3)
    assert verify_sound_provenance(sound_dir / "oto.json", table)["cues_sha256"] == table.sha256

    table_edited = shifted(table, "b0", dt=0.05)
    with pytest.raises(ValueError, match="cues_sha256"):
        verify_cloth_provenance(cloth_file, table_edited)
    with pytest.raises(ValueError, match="cues_sha256"):
        verify_sound_provenance(sound_dir / "oto.json", table_edited)


def test_line_light_packer_conserves_flux_and_matches_quadrature() -> None:
    pa = np.array([0.5, 2.0, 0.4])
    pb = np.array([0.5, 2.0, 6.4])
    rod_line = Line(np.stack([pa, pb]), w=0.06, a=1.5, c=(0.6, 0.5, 1.0), level=0, id="rod")
    packed = pack([rod_line], limit=8)
    assert packed["n"] == 1
    seg_len = float(np.linalg.norm(packed["B"][0, :3] - packed["A"][0, :3]))
    assert seg_len == pytest.approx(6.0, rel=1e-4)
    flux_in = 6.0 * 1.5 * np.array([0.6, 0.5, 1.0])
    flux_out = seg_len * packed["C"][0]
    assert np.allclose(flux_in, flux_out, rtol=1e-4)

    recv_p = np.array([0.0, 0.0, 0.0])
    recv_n = np.array([0.0, 0.3, 0.9539392])
    analytic = eval_bolt_diffuse(packed, recv_p, recv_n, wrap=0.0)
    steps = 800
    s_grid = (np.arange(steps) + 0.5) / steps
    pts_q = pa[None] + (pb - pa)[None] * s_grid[:, None]
    delta = pts_q - recv_p[None]
    r2 = (delta * delta).sum(axis=1) + (0.03**2)
    cos_theta = np.maximum(0.0, (delta @ recv_n) / np.sqrt(r2))
    ds = float(np.linalg.norm(pb - pa)) / steps
    quad = float((cos_theta / r2 * ds).sum()) * (1.5 * np.array([0.6, 0.5, 1.0])) / math.pi
    assert np.allclose(analytic, quad, rtol=0.02)


def test_stage_v2_builder_and_hybrid_textures_are_deterministic(tmp_path: Path) -> None:
    stage_spec = {
        "schema": "stage/0.1",
        "seed": 11,
        "parts": [
            {"kind": "ground", "name": "g", "reach": 30.0, "na": 36, "nr": 18},
            {"kind": "ring_stones", "name": "ring", "r0": 2.2, "r1": 2.8, "count": 10},
            {"kind": "lantern", "name": "lan", "at": [-2.0, 2.5, 0.0], "height": 1.8},
            {"kind": "canopy", "name": "canopy_v2", "rows": 6, "cols": 12},
            {"kind": "maple_tree", "name": "maple", "at": [3.2, 4.0, 0.0], "clusters": 8},
        ],
    }
    r1 = build_stage_v2(stage_spec, tmp_path / "s1.npz")
    r2 = build_stage_v2(stage_spec, tmp_path / "s2.npz")
    assert len(r1["P"]) > 500
    assert len(r1["lamps"]) == 1
    for key in ("P", "N", "C", "M", "U", "F"):
        assert np.array_equal(r1[key], r2[key])
    dome_a, norm_a = synthesize_sky_dome_v2(128, 64, seed=99)
    dome_b, norm_b = synthesize_sky_dome_v2(128, 64, seed=99)
    assert np.array_equal(dome_a, dome_b) and np.array_equal(norm_a, norm_b)
    assert dome_a.shape == (64, 128, 3) and norm_a.shape == (64, 128, 4)
    canopy_rgba = synthesize_canopy_v2(128, 64, seed=99)
    stone_rgb = synthesize_wet_stone_v2(64, seed=99)
    assert canopy_rgba.shape == (64, 128, 4) and int(np.ptp(canopy_rgba[..., 3])) > 100
    assert stone_rgb.shape == (64, 64, 3) and int(np.ptp(stone_rgb)) > 15


def _make_synthetic_character_folder(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 6))
    uv = np.c_[gx.ravel(), gy.ravel()].astype("f4")
    pts = np.c_[(gx.ravel() - 0.5) * 0.4, np.zeros(30), 1.0 - gy.ravel() * 0.6].astype("f4")
    nrms = np.tile([0.0, -1.0, 0.0], (30, 1)).astype("f4")
    joints = np.zeros((30, 4), dtype="i4")
    weights = np.c_[np.ones(30), np.zeros((30, 3))].astype("f4")
    tris = []
    for r in range(5):
        for c in range(4):
            i = r * 5 + c
            tris.extend([[i, i + 5, i + 6], [i, i + 6, i + 1]])
    faces = np.array(tris, dtype="i4")
    np.savez(
        root / "body.npz", P=pts, N=nrms, J=joints, W=weights, T=uv, ink=np.ones(30, dtype="f4"), F=faces, L=faces
    )
    body_json = {
        "scale": 0.001,
        "palette": {"skin_shadow": [0.70, 0.68, 0.66], "skin_knee": 2.6},
        "parts": [
            {
                "name": "cape",
                "kind": 6,
                "tex": 0,
                "gloss": -1,
                "v0": 0,
                "nv": 30,
                "first": 0,
                "count": len(faces),
                "lo": 0,
                "ln": len(faces),
                "ink": 0.0,
                "ink_rgb": [0.1, 0.1, 0.1],
                "cull": False,
                "shade": [0.5, 0.5, 0.5],
            }
        ],
    }
    rig_json = {
        "skel": {
            "names": ["root", "head"],
            "parent": [-1, 0],
            "kind": [0, 0],
            "main": [0, 1],
            "head": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.25]],
        }
    }
    (root / "body.json").write_text(json.dumps(body_json), encoding="utf-8")
    (root / "rig.json").write_text(json.dumps(rig_json), encoding="utf-8")
    np.save(root / "tex0.npy", np.full((8, 8, 3), 180, dtype=np.uint8))

    face_dir = root / "face"
    face_dir.mkdir(exist_ok=True)
    fv = np.array(
        [[-0.05, -0.05, 1.18], [0.05, -0.05, 1.18], [0.05, -0.04, 1.32], [-0.05, -0.04, 1.32]], dtype="f4"
    )
    ff = np.array([[0, 1, 2, 3]], dtype="i4")
    fuv = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], dtype="f4")
    np.savez(
        face_dir / "parts.npz",
        face_skin_v=fv,
        face_skin_f=ff,
        face_skin_uv=fuv,
        face_skin_k_smile=np.full_like(fv, 0.002),
    )
    (face_dir / "meta.json").write_text(
        json.dumps({"objects": [{"name": "face_skin", "material": "skin"}]}), encoding="utf-8"
    )
    (face_dir / "ex.json").write_text(
        json.dumps({"lid": {"R": {"rest": [0.0] * 48}, "L": {"rest": [0.0] * 48}}}), encoding="utf-8"
    )
    return root


def test_character_landmarks_palette_cloth_and_kaku_bspline(tmp_path: Path) -> None:
    char_dir = _make_synthetic_character_folder(tmp_path / "char2")
    rig = CharacterRig(char_dir, face=True)
    assert rig.head_bone == 1
    assert 1.18 < rig.landmarks.chin_z < rig.landmarks.mouth_z < rig.landmarks.nose_z < 1.32
    u_pal = rig.palette.shader_uniforms()
    assert u_pal["uSkinShadow"] == (0.70, 0.68, 0.66)
    assert u_pal["uSkinKnee"] == pytest.approx(2.6)
    assert CharacterPalette().skin_shadow[2] - CharacterPalette().skin_shadow[0] < 0.05

    n_frames = 6
    times = np.arange(n_frames) / 30.0
    mats = np.tile(np.eye(3, 4, dtype="f4"), (n_frames, 2, 1, 1))
    table_calm = CueTable({"schema": "cues/0.1", "duration_s": 0.5, "cues": []})
    table_gust = CueTable(
        {
            "schema": "cues/0.1",
            "duration_s": 0.5,
            "cues": [
                {"id": "land", "kind": "landing", "time_s": 0.02, "strength": 1.8, "origin_m": [0.0, -0.5, 0.0]}
            ],
        }
    )
    cloth_spec = {
        "schema": "nuno/0.1",
        "sub": 6,
        "settle_s": [0.05, 0.05],
        "even": 0.0,
        "pieces": [{"name": "cape", "cage": "cape", "grid": [5, 6], "top": "v0", "hold_m": 0.12, "fade_m": 0.12}],
    }
    p_calm, _ = NunoSolver(rig, mats, times, table_calm, cloth_spec).run()
    p_gust, n_gust = NunoSolver(rig, mats, times, table_gust, cloth_spec).run()
    assert float(np.linalg.norm(p_gust[-1] - p_calm[-1])) > 0.005
    posed = rig.pose(mats[-1], {"smile": 0.5}, cloth=(np.arange(30), p_gust[-1], n_gust[-1]))
    assert posed.shape == (rig.n, 6)

    still_pts = np.array([[0.0, 0.0, 1.18], [0.0, 0.0, 1.32], [0.06, -0.02, 1.25]])
    body_pts = np.array([[0.02, -0.05, 1.24], [0.03, -0.045, 1.26]])
    views = [
        {
            "yaw": 30.0,
            "pitch": 0.0,
            "P": body_pts,
            "e": [[1.0, 0.0], [1.0, 0.0]],
            "d": [0.0025, 0.0020],
            "w": [1.0, 1.0],
        }
    ]
    kaku = fit_kaku(views, still_pts, body_pts, tmp_path / "kaku.npz", centre=(0.0, 0.0, 1.25), head_bone=1)
    assert float(np.abs(kaku.offset(0.0, 0.0)("face_skin", body_pts)).max()) == 0.0
    off_pos = kaku.offset(30.0, 0.0)("face_skin", body_pts)
    off_neg = kaku.offset(-30.0, 0.0)("face_skin", body_pts * [-1.0, 1.0, 1.0])
    assert float(np.linalg.norm(off_pos)) > 0.0003
    assert np.allclose(off_pos[:, 0], -off_neg[:, 0], atol=1e-5)


def test_sound_7_layers_lufs_ceiling_and_thunder_shift_causality(tmp_path: Path) -> None:
    cues_doc = {
        "schema": "cues/0.1",
        "duration_s": 1.4,
        "cues": [
            {"id": "amb", "kind": "ambience", "time_s": 0.0, "life_s": 1.4, "strength": 0.7},
            {
                "id": "bolt1",
                "kind": "bolt",
                "time_s": 0.25,
                "life_s": 0.35,
                "strength": 1.5,
                "from_m": [0.0, 2.0, 11.0],
                "to_m": [0.0, 2.0, 0.0],
            },
            {
                "id": "land1",
                "kind": "landing",
                "after": "bolt1",
                "dt_s": 0.01,
                "life_s": 0.9,
                "strength": 1.1,
                "origin_m": [0.0, 2.0, 0.0],
                "body": True,
            },
            {
                "id": "arc1",
                "kind": "ring",
                "after": "bolt1",
                "dt_s": 0.04,
                "life_s": 0.4,
                "strength": 0.9,
                "origin_m": [0.0, 2.0, 0.02],
                "radius_m": [0.3, 1.8],
            },
            {
                "id": "col1",
                "kind": "column",
                "time_s": 0.3,
                "life_s": 0.5,
                "strength": 0.8,
                "origin_m": [0.0, 2.0, 0.0],
                "radius_m": 0.7,
            },
            {
                "id": "rise1",
                "kind": "rise",
                "time_s": 0.6,
                "life_s": 0.5,
                "strength": 0.9,
                "origin_m": [0.0, 1.5, 0.0],
            },
        ],
    }
    cam_doc = {
        "schema": "camera/0.1",
        "shots": [{"t0": 0.0, "t1": 1.4, "rows": [[0.0, 0.0, -5.0, 1.5, 0.0, 2.0, 1.2, 45.0, 0.0, 6.0, 2.8]]}],
    }
    t0 = CueTable(cues_doc)
    cam0 = StormCamera(cam_doc, table=t0)
    pic_path = tmp_path / "oto.png"
    meta = write_sound_bundle(tmp_path / "snd", t0, cam0, picture_path=pic_path)
    assert set(meta["layers"]) == {"thunder", "arc", "charge", "impact", "water", "cloth", "ambience"}
    assert -17.0 <= float(meta["lufs"]) <= -15.5
    assert float(meta["true_peak_db"]) <= -1.0
    assert pic_path.is_file() and pic_path.stat().st_size > 2000

    t1 = shifted(t0, "bolt1", dt=0.100)
    th0 = render_sound(t0, cam0, only=("thunder",))["thunder"]
    th1 = render_sound(t1, StormCamera(cam_doc, table=t1), only=("thunder",))["thunder"]
    env0 = (th0**2).sum(axis=1)
    env1 = (th1**2).sum(axis=1)
    onset0 = int(np.flatnonzero(env0 > float(env0.max()) * 0.15)[0]) / 48000.0
    onset1 = int(np.flatnonzero(env1 > float(env1.max()) * 0.15)[0]) / 48000.0
    assert (onset1 - onset0) == pytest.approx(0.100, abs=0.005)


def test_shaders_stage_v2_determinism_contracts_and_cli_storm_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in SHADER_SOURCES:
        inc = (
            ("common", "bolt", "rest", "surface")
            if name == "stage.frag"
            else (
                ("common", "bolt", "rest") if name == "figure.frag" else (("common",) if name == "sky.frag" else ())
            )
        )
        assembled = assemble_shader(name, inc)
        assert assembled.startswith("#version 330")
        assert "#include" not in assembled
    stage_frag = assemble_shader("stage.frag", ("common", "bolt", "rest", "surface"))
    assert "dFdx(st_uv)" in stage_frag and "textureGrad(uCanopyTex" in stage_frag
    assert stage_frag.index("dFdx(st_uv)") < stage_frag.index("if(uMirror==1")
    assert "textureLod(b," in assemble_shader("dof.frag")
    assert "softSkinKnee" in assemble_shader("figure.frag", ("common", "bolt", "rest"))
    assert "piezo" in assemble_shader("water.frag")

    spec_path = make_demo_storm_spec(tmp_path / "demo_ws")
    out_seq = tmp_path / "out_seq"
    rc = cli.main(["storm", str(spec_path), str(out_seq), "--backend", "cpu", "--frames", "0", "12", "24"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["accepted"] is False
    assert payload["technical_pass"] is True
    assert payload["backend"] == "cpu"
    assert (out_seq / "sound" / "mix.wav").is_file()
    assert (out_seq / "frames_beauty" / "frame_0012.png").is_file()

    out_single = tmp_path / "out_single"
    res_api = api.run_storm(api.StormRequest(spec=spec_path, target=out_single, frames=[24], backend="cpu"))
    assert res_api["accepted"] is False and res_api["technical_pass"] is True
    sha_seq = {row["T"]: row["sha256"] for row in payload["frames"]}[24]
    sha_single = res_api["frames"][0]["sha256"]
    assert sha_seq == sha_single
    assert payload["frames"][1]["mean_luma"] > payload["frames"][0]["mean_luma"]


def test_breath_ignores_silent_bolts_and_unannotated_camera_shake_caps_at_strongest_bolt() -> None:
    from aether.storm.sound import _breath

    base_landing = {
        "id": "land0",
        "kind": "landing",
        "time_s": 0.20,
        "life_s": 0.6,
        "strength": 1.2,
        "origin_m": [0.0, 2.0, 0.0],
        "body": True,
    }
    voiced_late = {
        "id": "late_bolt",
        "kind": "bolt",
        "time_s": 1.30,
        "life_s": 0.3,
        "strength": 1.4,
        "from_m": [0.0, 2.0, 12.0],
        "to_m": [0.0, 2.0, 0.0],
        "voice": 1.0,
    }
    silent_mid = [
        {
            "id": f"mute_{k}",
            "kind": "bolt",
            "time_s": 0.55 + 0.15 * k,
            "life_s": 0.25,
            "strength": 1.3,
            "from_m": [1.0, 3.0, 12.0],
            "to_m": [1.0, 3.0, 0.0],
            "voice": 0.0,
        }
        for k in range(3)
    ]
    t_grid = np.linspace(0.0, 1.6, 161)
    g_without_mutes = _breath(
        CueTable({"schema": "cues/0.1", "duration_s": 1.6, "cues": [base_landing, voiced_late]}),
        t_grid,
    )
    g_with_mutes = _breath(
        CueTable({"schema": "cues/0.1", "duration_s": 1.6, "cues": [base_landing, *silent_mid, voiced_late]}),
        t_grid,
    )
    assert np.allclose(g_with_mutes, g_without_mutes, atol=1e-12)
    assert float(g_with_mutes[95]) < 0.20

    cam_spec = {
        "schema": "camera/0.1",
        "bolt_shake_deg": 0.20,
        "shots": [{"t0": 0.0, "t1": 1.5, "rows": [[0.0, 0.0, -5.0, 1.5, 0.0, 2.0, 1.2, 45.0, 0.0, 6.0, 2.8]]}],
    }
    one_bolt = CueTable(
        {
            "schema": "cues/0.1",
            "duration_s": 1.5,
            "cues": [
                {
                    "id": "b0",
                    "kind": "bolt",
                    "time_s": 0.40,
                    "life_s": 0.35,
                    "strength": 1.6,
                    "from_m": [0.0, 2.0, 14.0],
                    "to_m": [0.0, 2.0, 0.0],
                }
            ],
        }
    )
    ten_bolts = CueTable(
        {
            "schema": "cues/0.1",
            "duration_s": 1.5,
            "cues": [
                {
                    "id": f"b{i}",
                    "kind": "bolt",
                    "time_s": 0.40,
                    "life_s": 0.35,
                    "strength": 1.6,
                    "seed": i + 1,
                    "from_m": [0.2 * i, 2.0, 14.0],
                    "to_m": [0.2 * i, 2.0, 0.0],
                }
                for i in range(10)
            ],
        }
    )
    cam_one = StormCamera(cam_spec, table=one_bolt)
    cam_ten = StormCamera(cam_spec, table=ten_bolts)
    sample_ts = np.linspace(0.40, 0.75, 71)
    max_shake_one = max(float(np.linalg.norm(cam_one.shake(float(ts)))) for ts in sample_ts)
    max_shake_ten = max(float(np.linalg.norm(cam_ten.shake(float(ts)))) for ts in sample_ts)
    max_turn_one = max(float(np.linalg.norm(cam_one.turn(float(ts)))) for ts in sample_ts)
    max_turn_ten = max(float(np.linalg.norm(cam_ten.turn(float(ts)))) for ts in sample_ts)
    assert max_shake_one > 0.002
    assert max_turn_one > 0.0005
    assert max_shake_ten <= max_shake_one * 1.0001
    assert max_turn_ten <= max_turn_one * 1.0001

    th_cracks0 = render_sound(
        CueTable(
            {
                "schema": "cues/0.1",
                "duration_s": 1.0,
                "cues": [
                    {
                        "id": "c0",
                        "kind": "bolt",
                        "time_s": 0.20,
                        "life_s": 0.3,
                        "strength": 1.5,
                        "cracks": 0,
                        "from_m": [0.0, 2.0, 120.0],
                        "to_m": [0.0, 2.0, 0.0],
                    }
                ],
            }
        ),
        cam_one,
        only=("thunder",),
    )["thunder"]
    th_cracks3 = render_sound(
        CueTable(
            {
                "schema": "cues/0.1",
                "duration_s": 1.0,
                "cues": [
                    {
                        "id": "c0",
                        "kind": "bolt",
                        "time_s": 0.20,
                        "life_s": 0.3,
                        "strength": 1.5,
                        "cracks": 3,
                        "from_m": [0.0, 2.0, 120.0],
                        "to_m": [0.0, 2.0, 0.0],
                    }
                ],
            }
        ),
        cam_one,
        only=("thunder",),
    )["thunder"]
    assert float((th_cracks3**2).sum()) > float((th_cracks0**2).sum()) * 1.05
