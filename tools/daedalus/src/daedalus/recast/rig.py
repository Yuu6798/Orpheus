"""A data-only copy of a fitted chain solver. Do not load a model's recipe when changing cast."""

import math
from dataclasses import asdict

import numpy as np

from ..contract import read, write
from ..coords import Coords
from ..craft.pieces import Frame
from ..craft.sway import Chain, Limits, Sway
from ..rig.skeleton import Skeleton


def snapshot(folder, sk, sway):
    if not sway or not sway.bars:
        raise ValueError("recast needs hanging parts and their collision bars")
    if sway.faces or any(b["solid"] is not None for b in sway.bars):
        raise ValueError("only numeric capsule rigs can be frozen for recast")
    if sway.wind_field is not None or sway.lookahead is not None:
        raise ValueError("provide wind_field and lookahead in the recast plan")
    if sway.layers:
        raise ValueError("recast rigs cannot store sway_layers")
    bars = []
    for bar in sway.bars:
        bars.append(
            dict(
                name=bar["name"],
                bone=bar["bone"],
                a=bar["a"].tolist(),
                b=bar["b"].tolist(),
                ra=float(bar["ra"]),
                rb=float(bar["rb"]),
            )
        )
    links = []
    for bone in sway.bones:
        row = dict(bone)
        for key in ("head", "tail", "wall"):
            if row[key] is not None:
                row[key] = row[key].tolist()
        if math.isnan(row["bend"]):
            row["bend"] = None
        links.append(row)
    data = dict(
        schema_version="daedalus-recast-rig/0.1",
        accepted=False,
        frame=asdict(sway.frame),
        rate=sway.rate,
        rounds=sway.rounds,
        settle=sway.settle,
        limits=asdict(sway.limits) if sway.limits else None,
        wind=list(sway.wind),
        bars=bars,
        bones=links,
        nodes={k: c.nodes.tolist() for k, c in sway.chains.items()},
        links=sway.links,
        sheets=sway.sheets,
        hair=sway.hair,
        cloth=sway.cloth,
    )
    # Require the serialized shape to round-trip on the actual rig before sealing.
    write(folder / "recast.json", data)
    restore(folder, sk.record(), {}, None)


def vector(value):
    point = np.asarray(value, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("expected a finite three-vector")
    return point


def skeleton(data):
    return Skeleton(
        data["names"],
        np.asarray(data["parent"], int),
        np.asarray(data["rest"], float),
        data["helpers"],
        data["chains"],
        data["sway"],
    )


def restore(folder, sk, options, field):
    data = read(folder / "recast.json")
    if data["schema_version"] != "daedalus-recast-rig/0.1" or data["accepted"] is not False:
        raise ValueError("invalid recast rig")
    frame = data["frame"]
    frame["coords"] = Coords(**frame["coords"])
    limits = Limits(**data["limits"]) if data["limits"] else None
    if not (1 <= data["rate"] <= 960 and 1 <= data["rounds"] <= 24 and 0 <= data["settle"] <= 8):
        raise ValueError("unsupported chain integration settings")
    sway = Sway(
        Frame(**frame),
        limits,
        rate=data["rate"],
        rounds=data["rounds"],
        settle=data["settle"],
        wind=data["wind"],
        wind_field=field,
        lookahead=options,
    )
    for row in data["bars"]:
        if row["bone"] not in sk["names"] or not 0 < min(row["ra"], row["rb"]) <= max(row["ra"], row["rb"]) <= 3:
            raise ValueError("invalid collision bar")
        sway.bars.append(dict(row, a=vector(row["a"]), b=vector(row["b"]), solid=None, frame=sway.frame))
    if [b["name"] for b in data["bones"]] != sk["names"][-len(data["bones"]) :]:
        raise ValueError("chain geometry does not match the model")
    for i, bone in enumerate(data["bones"]):
        for key in ("head", "tail", "wall"):
            if bone[key] is not None:
                bone[key] = vector(bone[key])
        if bone["bend"] is None:
            bone["bend"] = np.nan
        if not -1 <= bone["above"] < i or not np.array_equal(
            bone["head"], sk["rest"][sk["names"].index(bone["name"])]
        ):
            raise ValueError("inconsistent chain hierarchy")
        sway.bones.append(bone)
        sway._at[bone["name"]] = i
    for name, values in data["nodes"].items():
        sway.chains[name] = Chain(name, sk["sway"][name], np.asarray(values, float))
    sway.links, sway.sheets = data["links"], data["sheets"]
    sway.hair, sway.cloth = data["hair"], data["cloth"]
    return sway
