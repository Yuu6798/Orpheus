"""Three-way edits of time × part cells and their explicit input dependencies."""

from collections import defaultdict, deque
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from ..io import PipelineError, read_json, sha256
from .revision_data import (
    DYNAMIC,
    REPORT,
    canonical,
    cell,
    compatible,
    copy_cell,
    object_only,
    partition,
    snapshot,
)

PLAN = "dance-revision-plan/0.1"
ACTIONS = {"merge", "cherry-pick", "rebase", "blame"}


@contextmanager
def _destination(target):
    target = Path(target).absolute()
    if target.exists() or target.is_symlink():
        raise ValueError("revision target already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "revision"
        stage.mkdir()
        yield stage
        files = {p.name: sha256(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_bytes(canonical(dict(accepted=False, files=files)) + b"\n")
        if target.exists():
            raise ValueError("revision target appeared during write")
        stage.rename(target)


def _clock(values):
    if not isinstance(values, list) or len(values) != 2 or any(type(n) is not int or n < 1 for n in values):
        raise ValueError("expected positive [numerator, denominator] fps")
    return values[0] / values[1]


def _selection(rows, parts, n):
    """External times are one-based, inclusive. No implicit empty selections."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected one or more cell selections")
    result = set()
    for row in rows:
        object_only(row, {"first", "last", "parts"})
        first, last, names = row["first"], row["last"], row["parts"]
        if (
            type(first) is not int
            or type(last) is not int
            or not 1 <= first <= last <= n
            or not isinstance(names, list)
            or not names
            or any(k not in parts for k in names)
        ):
            raise ValueError("invalid part or time selection")
        result.update((k, f) for k in names for f in range(first - 1, last))
    return result


def _edges(entries, parts):
    if not isinstance(entries, list):
        raise ValueError("expected dependency list")
    result = []
    for entry in entries:
        object_only(entry, {"source", "target", "before", "after"})
        src, dest = entry["source"], entry["target"]
        before, after = entry.get("before", 0), entry.get("after", 0)
        if src not in parts or dest not in parts or any(type(i) is not int or i < 0 for i in (before, after)):
            raise ValueError("invalid dependency")
        result.append((src, dest, before, after))
    # Restrict dependencies to a DAG. Temporal feedback is a finite read
    # window on an upstream input, never an unbounded graph traversal.
    waiting = set(parts)
    while waiting:
        blocked = {dest for src, dest, _, _ in result if src in waiting}
        if waiting <= blocked:
            raise ValueError("cyclic dependencies")
        waiting.intersection_update(blocked)
    return result


def _closure(start, edges, n, *, backward):
    graph = defaultdict(list)
    for src, dest, before, after in edges:
        if backward:
            graph[dest].append((src, before, after))
        else:
            graph[src].append((dest, after, before))
    seen = set(start)
    work = deque(start)
    while work:
        part, f = work.popleft()
        for name, left, right in graph[part]:
            for j in range(max(0, f - left), min(n, f + right + 1)):
                item = (name, j)
                if item not in seen:
                    seen.add(item)
                    work.append(item)
    return seen


def _spans(items, owners=None):
    rows = []
    for part, f in sorted(items):
        origin = owners[part, f] if owners is not None else None
        if rows and rows[-1]["part"] == part and rows[-1]["last"] == f and rows[-1].get("origin") == origin:
            rows[-1]["last"] = f + 1
        else:
            row = dict(part=part, first=f + 1, last=f + 1)
            if origin is not None:
                row["origin"] = origin
            rows.append(row)
    return rows


def _origins(source, assignments):
    if source.previous is None:
        return defaultdict(lambda: source.fingerprint)
    if canonical(source.previous["partition"]) != canonical(assignments):
        raise ValueError("revision part layout differs")
    origins = {}
    for row in source.previous["origins"]:
        for f in range(row["first"] - 1, row["last"]):
            key = (row["part"], f)
            if key in origins or key[0] not in assignments or not 0 <= f < source.frames:
                raise ValueError("invalid provenance range")
            origins[key] = row["origin"]
    if len(origins) != len(assignments) * source.frames:
        raise ValueError("incomplete provenance")
    return origins


def _blame(root, plan):
    object_only(plan, {"schema_version", "operation", "revision", "fps", "select", "accepted"})
    source = snapshot(root, plan["revision"], _clock(plan["fps"]))
    report = source.previous
    if report is None:
        raise ValueError("blame requires a revision record")
    groups = partition(source, report["parts"])
    owners = _origins(source, groups)
    edges = _edges(report["dependencies"], groups)
    selected = _selection(plan["select"], groups, source.frames)
    upstream = _closure(selected, edges, source.frames, backward=True)
    return dict(
        schema_version="dance-revision-blame/0.1",
        operation="blame",
        accepted=False,
        revision=source.fingerprint,
        engine_sha256=source.engine,
        status="traced",
        selected=_spans(selected, owners),
        dependencies=_spans(upstream - selected, owners),
        inputs=[dict(T=f + 1, part=k, sha256=cell(source, groups[k], f)) for k, f in sorted(upstream)],
    )


def _resolve(root, plan):
    operation = plan["operation"]
    fields = {"schema_version", "operation", "fps", "parts", "dependencies", "accepted", "base", "ours", "theirs"}
    if operation == "cherry-pick":
        fields.add("select")
    object_only(plan, fields)
    fps = _clock(plan["fps"])
    sources = {key: snapshot(root, plan[key], fps) for key in ("base", "ours", "theirs")}
    base, ours, theirs = sources.values()
    compatible(base, ours)
    compatible(base, theirs)
    if ours.engine != base.engine:
        raise ValueError("ours and base must use the same engine")
    rebase = operation == "rebase"
    if rebase:
        if not base.engine or not theirs.engine or theirs.engine == base.engine:
            raise ValueError("rebase needs distinct source and destination engine hashes")
    elif theirs.engine != base.engine:
        raise ValueError("engine mismatch, rebase required")
    spec = plan.get("parts", {})
    groups = partition(base, spec)
    origins = {name: _origins(s, groups) for name, s in sources.items()}
    dependencies = plan.get("dependencies", [])
    edges = _edges(dependencies, groups)
    n = base.frames
    wanted = _selection(plan["select"], groups, n) if operation == "cherry-pick" else None
    baseline = theirs if rebase else ours
    # Keep inputs intact. A conflict never publishes partially merged arrays.
    content = deepcopy(baseline.content)
    dirty = set()
    owners = {}
    conflicts = []
    for k, group in groups.items():
        for i in range(n):
            key = (k, i)
            old, a, b = (cell(s, group, i) for s in sources.values())
            if wanted is not None and key not in wanted:
                b = old
            if a != old and b != old and a != b:
                conflicts.append(dict(part=k, T=i + 1, base=old, ours=a, theirs=b))
                continue
            if a == b:
                branch = "base" if a == old else ("theirs" if rebase else "ours")
            else:
                branch = "theirs" if a == old else "ours"
            owners[key] = origins[branch][key]
            if a != b and branch == ("ours" if rebase else "theirs"):
                copy_cell(content, sources[branch], group, i)
                dirty.add(key)
    record = dict(
        schema_version=REPORT,
        accepted=False,
        operation=operation,
        frames=n,
        fps=fps,
        sources={k: s.fingerprint for k, s in sources.items()},
        engine_sha256=baseline.engine,
        parts=spec,
        partition=groups,
        dependencies=dependencies,
        conflicts=conflicts,
        preflight="not_run",
        outputs={},
        sha256={},
    )
    if conflicts:
        return dict(**record, status="conflict"), None
    affected = _closure(dirty, edges, n, backward=False)
    return dict(
        **record,
        status="written",
        origins=_spans(owners, owners),
        changed=_spans(dirty),
        affected=_spans(affected),
        relative_to="theirs" if rebase else "ours",
        invalidate_prior_engine=rebase,
    ), content


def execute(filename, target):
    """Publish a new numerical input set, a conflict-only report or a trace."""
    try:
        path = Path(filename).resolve(strict=True)
        plan = read_json(path, finite_floats=True)
        if (
            not isinstance(plan, dict)
            or plan.get("schema_version") != PLAN
            or plan.get("operation") not in ACTIONS
            or plan.get("accepted", False) is not False
        ):
            raise ValueError("invalid dance revision plan")
        if plan["operation"] == "blame":
            record, data, name = _blame(path.parent, plan), None, "blame.json"
        else:
            record, data = _resolve(path.parent, plan)
            name = "revision.json"
        with _destination(target) as folder:
            if data is not None:
                for kind, value in sorted(data.items()):
                    output = folder / ("cameras.json" if kind == "camera" else f"{kind}.npz")
                    if kind in DYNAMIC:
                        np.savez(output, **value)
                    else:
                        output.write_bytes(canonical(value) + b"\n")
                    record["outputs"][kind] = output.name
                    record["sha256"][kind] = sha256(output)
            (folder / name).write_bytes(canonical(record) + b"\n")
        return dict(
            status=record["status"],
            operation=record["operation"],
            accepted=False,
            conflicts=len(record.get("conflicts", [])),
            report=name,
        )
    except (OSError, TypeError, ValueError, KeyError, AttributeError, ArithmeticError, BadZipFile) as exc:
        raise PipelineError(f"動作の版を照合できません。{exc}") from exc
