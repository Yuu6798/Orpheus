"""What a solved dance keeps for its next version, and the file of plain arrays it is kept in.

A motion alone is not enough to go on from. The balance moves a draft by a few small numbers per frame, so the next
version (``again``) needs the draft, these numbers, and what the sheet has said.
"""

import json
from dataclasses import asdict

import numpy as np

from ..jobs import digest_json
from ..motion import SIDES, fingerprint, rate, require

SCHEMA = "terpsichore-dance-state/0.1"
CLOCK = "bpm", "beats", "origin"
EVERYWHERE = "legs_apart", "head_ride"  # numbers of a sheet that count in every frame
# The draft with what it was made of; the path of the pelvis and the turns of the rough solution (``zero``, ``early``) and
# of the solution (``root``, ``turn``); the motion. The turns of all bones can be read from the draft.
NUMBERS = "level", "feet", "breath", "curls", "draft", "zero", "early", "root", "turn", "motion"


def plain(value):
    """Any part of a sheet as text. Equal parts give equal text, also when one of them comes out of a file."""
    return json.dumps(value, sort_keys=True, allow_nan=False, default=lambda v: v.tolist())


def said(score):
    """What a sheet says beside its numbers per frame (``again.tracks``).

    ``rows``: where a row belongs, its text, its first and its last beat; ``uneven``: beat and unevenness of every row of an arm.
    """
    rows = [["stops", plain(stop), *stop] for stop in score["stops"]]
    for name in ("hips", "chest", "face"):
        rows += [[name, plain(r), r["beat"], r["beat"]] for r in score[name]]
    for s in SIDES:
        arm = [({k: v for k, v in r.items() if k != "uneven"}, r["beat"]) for r in score["arms"][s]]
        rows += [[s, plain(r), beat, beat] for r, beat in arm]
    return dict(
        everywhere={k: score[k] for k in (*CLOCK, *EVERYWHERE)},
        rows=rows,
        uneven={s: [[r["beat"], *r["uneven"]] for r in score["arms"][s]] for s in SIDES},
    )


def apart(tree, arrays, name=""):
    """The tree with the name of an array in the place of each. The arrays themselves go into ``arrays``."""
    if isinstance(tree, dict):
        return {k: apart(v, arrays, f"{name}{k}_") for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [apart(v, arrays, f"{name}{i}_") for i, v in enumerate(tree)]
    arrays[name[:-1]] = np.asarray(tree)
    return name[:-1]


def together(tree, arrays):
    if isinstance(tree, dict):
        return {k: together(v, arrays) for k, v in tree.items()}
    if isinstance(tree, list):
        return [together(v, arrays) for v in tree]
    return arrays[tree]


def dancer(who):
    """Everything about a body that a dance depends on, as one number."""
    body, bind, profile, notes = who.given
    return digest_json(dict(body=asdict(body), bind=fingerprint(bind), profile=profile, notes=notes))


def packed(state, who, fps):
    """The arrays of a file. ``about`` tells in JSON what they are, whose dance it is, and what the sheet has said."""
    tracks = state["tracks"]
    arrays = {"tracks": np.hstack(list(tracks.values()))}
    about = dict(
        schema_version=SCHEMA,
        character=dancer(who),
        fps=[fps.numerator, fps.denominator],
        said=state["said"],
        failed=state["failed"],
        tracks=[[*name, v.shape[1]] for name, v in tracks.items()],
        numbers=apart({k: state[k] for k in NUMBERS}, arrays),
    )
    return {"about": np.array(plain(about)), **arrays}


def unpacked(arrays, who, fps):
    """The state out of the arrays of such a file, if it belongs to this body and this clock."""
    text = arrays.get("about")
    about = json.loads(str(text)) if text is not None and text.ndim == 0 and text.dtype.kind == "U" else {}
    if not isinstance(about, dict) or about.get("schema_version") != SCHEMA:
        raise ValueError(f"the version before has to be the state.npz of a dance ({SCHEMA})")
    require(about, "character", "fps", "said", "failed", "tracks", "numbers")
    if about["character"] != dancer(who):
        raise ValueError("the version before was danced by another body: solve this dance as a whole")
    if rate(about["fps"]) != fps:
        raise ValueError("the version before has another number of frames per second: solve this dance as a whole")
    ends = np.cumsum([width for *_, width in about["tracks"]])[:-1]
    each = np.split(arrays["tracks"], ends, axis=1)
    tracks = {(group, name): v for (group, name, _), v in zip(about["tracks"], each, strict=True)}
    return dict(said=about["said"], failed=about["failed"], tracks=tracks, **together(about["numbers"], arrays))
