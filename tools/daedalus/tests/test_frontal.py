"""Registration and eyelid motion on a generated frontal study."""

import numpy as np
import pytest

from daedalus.drawings.frontal import hue_mask, insert, sampler
from daedalus.drawings.frontal.eyes import find_lids
from daedalus.drawings.frontal.tween import register


def plate():
    picture = np.empty((280, 384, 3), np.uint8)
    picture[:] = [250, 225, 204]
    for x in [144, 244]:
        picture[109:113, x - 21 : x + 21] = [55, 20, 30]
        picture[114:126, x - 10 : x + 10] = [5, 195, 250]
        picture[127:130, x - 15 : x + 15] = [200, 102, 135]
    return picture, hue_mask(picture, (85, 120))


def test_blink_and_registration_preserve_the_original():
    picture, mask = plate()
    ref = picture.copy()
    eyes, lids = find_lids(picture, mask)
    np.testing.assert_array_equal(eyes, [[144, 120], [244, 120]])
    assert len(lids) == 2
    face = np.tile(eyes, (4, 1, 1))
    hair = np.tile([[102.0, 87.0]], (4, 1, 1))
    torso = np.tile([[194.0, 120.0], [194.0, 250.0]], (4, 1, 1))

    def draw(kernel):
        frames = list(
            insert(
                picture, mask, face, hair, torso, fps=30, size=(64, 52), closure=[0, 1, 0], zoom=0, kernel=kernel
            )
        )
        assert [(f.frame, f.closure) for f in frames] == [(0, 0.0), (1, 1.0), (2, 0.0)]
        assert all(f.angle_deg == 0.0 and f.rgb.dtype == np.uint8 and f.hair_px == 0 for f in frames)
        for frame in frames:
            np.testing.assert_allclose(frame.eyes.mean(axis=0), [31.5, 52 * 0.618 - 0.5])
        return np.stack([f.rgb for f in frames])

    plain = draw(None)
    np.testing.assert_array_equal(draw(sampler()), plain)
    np.testing.assert_array_equal(plain[0], plain[2])
    assert np.any(plain[0] != plain[1])
    np.testing.assert_array_equal(ref, picture)


def test_motion_tracks_need_a_reference_and_a_pair_of_open_eyes():
    pic, mask = plate()
    with pytest.raises(ValueError):
        find_lids(pic, np.zeros_like(mask))
    with pytest.raises(ValueError):
        hue_mask(pic, (120, 85))
    eyes, _ = find_lids(pic, mask)
    targets = np.tile(eyes, (6, 1, 1))
    with pytest.raises(ValueError):
        register(eyes, targets[:, ::-1], targets, targets, fps=30)
    with pytest.raises(ValueError):
        register(eyes, targets, targets[:-1], targets, fps=30)
    with pytest.raises(ValueError):
        next(insert(pic, mask, targets, targets, targets, fps=30, size=(42, 42), closure=[0.0, 1.0, 0.0]))
    moving = targets.copy()
    moving[2:4, 0, 0] += 2.0
    pose = register(eyes, targets, targets, moving, fps=30)
    assert abs(pose.lag).max() > 0 and abs(pose.lag[-1]) < 1.0e-8
