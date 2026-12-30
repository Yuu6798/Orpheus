"""A character in blocks, and the ledger that keeps what every block gave for as long as nothing it read has changed.

    def assemble(ctx):
        fringe = ctx.block("hair.front", locks, FRONT)
        yield from ctx.block("head", head)
        ctx.block("face.paint", face_paint, fringe["covers"])  # paints a picture and has no parts
        yield from fringe

    daedalus build SPEC OUT --ledger LEDGER    every file as without a ledger, bit for bit, only sooner
    daedalus look SPEC OUT --ledger LEDGER     pictures with light and shadow, and which part is in every pixel

A block is a function at the top of the recipe. It gets ctx and the values that are handed to it, and gives its parts.
With `ctx.give(name=value)` it hands out more than parts: block["name"]. Five to seven blocks are enough. Whatever is
smoothed as one surface, packed into one picture or stacked on each other belongs into one block.

What a block gave is used again if all this is as before: the code that it reaches, the values handed to it, what it
read through ctx, the engine and the versions below it. The reading is written down as it happens, so a recipe
declares nothing. What comes after the blocks (shares, motion, sheets of pictures) is kept by the bytes that go into
it, and so are pieces of a block that take long: `craft.locks.dress` paints only those locks again that look different.
So an old entry never gets into a figure that it does not belong to.
"""

import ast
import functools
import hashlib
import io
import json
import os
import platform
import random
import subprocess
import symtable
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from copy import copy
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import Any

import numpy as np
from PIL import Image

from .contract import canonical, digest, engine, environment, read, write
from .craft.pieces import Finished
from .crew import CORES, beside, held, keeping, together
from .geometry.mesh import PartMesh
from .look.paint import GROUPS
from .render import laid, nearest
from .rig.bind import bind, rule

SCHEMA = "daedalus-ledger/0.1"
# Bytes that a ledger may take before the entries go that were not asked for the longest. DAEDALUS_ROOM gives it in GB
ROOM = int(float(os.environ.get("DAEDALUS_ROOM") or 2) * 1024**3)
RECIPE = "daedalus_recipe"
PARTS = {cls.__name__: cls for cls in (PartMesh, Finished)}
# Code with one of these may reach things that it does not name. It stands on the whole recipe and on every input
SLY = {"globals", "locals", "eval", "exec", "compile", "__import__", "importlib", "sys", "inspect", "__file__"}
FICKLE = (Iterator, random.Random, np.random.Generator, np.random.RandomState, np.random.BitGenerator)


class Odd(TypeError):
    """A value that cannot be told apart by its contents."""

    def __init__(self, value):
        kind = type(value)
        super().__init__(f"{kind.__module__}.{kind.__qualname__}")
        self.value = value


# ---- Plain values: what tells them apart, and how they are stored


def feed(h, value, code=None):
    """Put all that makes up a value into a hash: kinds, shapes and the last bit. code(f) stands for a function."""
    kind = type(value)
    if kind is np.ndarray or isinstance(value, np.generic):
        a = np.asarray(value)
        if a.dtype.hasobject:
            raise Odd(value)
        h.update(f"array {a.dtype.str} {a.shape};".encode())
        if a.size:
            h.update(np.ascontiguousarray(a).reshape(-1).view(np.uint8))
    elif value is None or value is ... or kind in (bool, int, float, complex, str, bytes, range, slice):
        text = value if kind is bytes else repr(value).encode()
        h.update(f"{kind.__name__} {len(text)};".encode() + text)
    elif kind in (list, tuple):
        h.update(f"{kind.__name__} {len(value)};".encode())
        for item in value:
            feed(h, item, code)
    elif kind is dict:
        h.update(f"dict {len(value)};".encode())
        for pair in value.items():
            feed(h, pair, code)
    elif kind in (set, frozenset):
        h.update(f"set {len(value)};".encode() + "".join(sorted(fingerprint(v, code) for v in value)).encode())
    elif isinstance(value, Block):
        h.update(f"block {value.content};".encode())
    elif kind is functools.partial:
        h.update(b"partial;")
        feed(h, (value.func, value.args, value.keywords), code)
    elif isinstance(value, (FunctionType, type)):
        if code is None:
            raise Odd(value)
        h.update(f"code {code(value)};".encode())
    elif hasattr(value, "__dict__") and kind.__module__.startswith(("daedalus.", RECIPE)):
        h.update(f"object {kind.__module__}.{kind.__qualname__};".encode())
        if kind.__module__ == RECIPE:
            feed(h, kind, code)
        feed(h, vars(value), code)
    else:
        raise Odd(value)


def compiled(code):
    """What a function does, wherever it stands in its file."""
    within = [compiled(c) if isinstance(c, CodeType) else c for c in code.co_consts]
    names = code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars
    counts = code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags
    return [code.co_code, code.co_exceptiontable, within, names, counts]


def named(code):
    """The names that a function looks up outside of itself, and those of attributes."""
    return {*code.co_names}.union(*(named(c) for c in code.co_consts if isinstance(c, CodeType)))


def fingerprint(value, code=None):
    h = hashlib.sha256()
    feed(h, value, code)
    return h.hexdigest()


def pack(value, arrays):
    """A value as JSON, with its arrays moved into a list."""
    kind = type(value)
    if value is None or kind in (bool, int, str) or (kind is float and np.isfinite(value)):
        return value
    if (kind is np.ndarray or isinstance(value, np.generic)) and not value.dtype.hasobject:
        arrays.append(value)
        return {"array": len(arrays) - 1, "one": isinstance(value, np.generic)}
    if kind is float:
        return {"float": repr(value)}
    if kind is list:
        return [pack(v, arrays) for v in value]
    if kind is tuple:
        return {"tuple": [pack(v, arrays) for v in value]}
    if kind is dict:
        return {"dict": [[pack(k, arrays), pack(v, arrays)] for k, v in value.items()]}
    if kind in PARTS.values():
        known = {k: v for k, v in vars(value).items() if k != "sdf_ref"}
        return {"part": kind.__name__, "solid": value.sdf_ref is not None, "of": pack(known, arrays)}
    raise Odd(value)


def unpack(data, arrays):
    if isinstance(data, list):
        return [unpack(v, arrays) for v in data]
    if not isinstance(data, dict):
        return data
    kind = next(iter(data))
    value = data[kind]
    if kind == "array":
        return arrays[value][()] if data["one"] else arrays[value]
    if kind == "float":
        return float(value)
    if kind == "tuple":
        return tuple(unpack(v, arrays) for v in value)
    if kind == "dict":
        return {unpack(k, arrays): unpack(v, arrays) for k, v in value}
    part = object.__new__(PARTS[value])  # it was checked when it was made
    vars(part).update(unpack(data["of"], arrays), sdf_ref=SOLID if data["solid"] else None)
    return part


def SOLID(points):
    raise ValueError("the solid of a part is not in the ledger")


def still(value):
    """A copy that nobody can write to, with rows one after the other. The last bits of a product depend on how its
    numbers lie in memory, and what was kept must not differ from what was just made."""
    if isinstance(value, np.ndarray):
        a = np.array(value, order="C")
        a.flags.writeable = False
        return a
    if type(value) in (list, tuple):
        return type(value)(still(v) for v in value)
    if type(value) is dict:
        return {k: still(v) for k, v in value.items()}
    return value


def following(file):
    """The next array of a file that is in memory, without a copy of it."""
    head = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    shape, turned, dtype = head[np.lib.format.read_magic(file)](file)
    if turned or dtype.hasobject:
        raise ValueError("no array of a ledger")
    a = np.frombuffer(file.getbuffer(), dtype, int(np.prod(shape, dtype=np.int64)), file.tell()).reshape(shape)
    file.seek(a.nbytes, 1)
    return a


def settled(value):
    """(the value as JSON, its arrays, the value again as it comes from a folder)"""
    arrays: list = []
    data = pack(value, arrays)
    arrays = [still(np.asarray(a)) for a in arrays]
    return data, arrays, unpack(data, arrays)


# ---- What the code of a block stands on


def statements(text):
    """The top level of a recipe, with a statement of its own for every name that is imported."""
    for node in ast.parse(text).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield from (type(node)(**(dict(ast.iter_fields(node)) | {"names": [name]})) for name in node.names)
        else:
            yield node


def made_by(node):
    """The names that a statement makes or changes. None for one that could do anything to any of them."""
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        names = {(a.asname or a.name).split(".")[0] for a in node.names}
        return None if "*" in names else names
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        targets += [n.target for n in ast.walk(node) if isinstance(n, ast.NamedExpr)]
        return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return set()  # a docstring
    return None


def used_by(node):
    """The names of the top level that a statement uses, those of the modules that it imports among them. A name that
    a function only uses for something of its own is none of them."""
    names, todo = set(), [symtable.symtable(ast.unparse(node), RECIPE, "exec")]
    while todo:
        table = todo.pop()
        todo += table.get_children()
        within = isinstance(table, symtable.Function)
        names |= {s.get_name() for s in table.get_symbols() if s.is_referenced() and (s.is_global() or not within)}
    for n in ast.walk(node):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {a.name.split(".")[0] for a in n.names} | {(getattr(n, "module", None) or "").split(".")[0]}
    return names


class Source:
    """The top level of a recipe. inputs() are the digests of all files of the design."""

    def __init__(self, path, module, inputs):
        body = list(statements(path.read_bytes()))
        self.module, self.inputs = module, inputs
        self.text = [hashlib.sha256(ast.dump(node).encode()).hexdigest() for node in body]  # without comments
        self.uses = [used_by(node) for node in body]
        self.behind: dict = {}  # name: the statements that make or change it
        self.always = []  # statements that may do anything
        for i, node in enumerate(body):
            names = made_by(node)
            if names is None:
                self.always.append(i)
            for name in names or ():
                self.behind.setdefault(name, []).append(i)

    def plain(self, name):
        """(what tells the present value of a name apart, the code within it), or None and what only its code tells."""
        value, inside = self.module.__dict__.get(name), []

        def label(thing):
            inside.append(thing)
            return f"{thing.__module__}.{thing.__qualname__}"

        if name not in self.module.__dict__ or isinstance(value, (FunctionType, type, ModuleType)):
            return None, [value]
        try:
            return fingerprint(value, label), inside
        except Odd as odd:
            return None, [odd.value]

    def reached(self, name):
        """What stands for all that a name leads to: the statements of code, and the present values of tables."""
        seen, values, todo = set(self.always), {}, [name, *(n for i in self.always for n in self.uses[i])]
        while todo:
            if (n := todo.pop()) in values:
                continue
            values[n], inside = self.plain(n)
            if any(isinstance(v, FICKLE) for v in inside):
                raise ValueError(
                    f"{n} at the top of the recipe changes whenever it is used. Make it inside the block"
                )
            for i in self.behind.get(n, ()) if inside else ():
                if i not in seen:
                    seen.add(i)
                    todo += self.uses[i]
        if any(SLY & self.uses[i] for i in seen):
            return fingerprint([self.text, self.inputs()])
        return fingerprint([[self.text[i] for i in sorted(seen)], dict(sorted(values.items()))])

    def of(self, thing):
        """What stands for a function or a class that is handed to a block."""
        module, name = thing.__module__, thing.__qualname__
        if module.startswith("daedalus.") and "<" not in name:
            return f"{module}.{name}"  # its file is part of every key
        if module != RECIPE or self.module.__dict__.get(name) is not thing:
            raise ValueError(f"{name} is no function or class at the top of the recipe")
        return self.reached(name)

    def inside(self, thing):
        """The same for one that a block made for itself, such as a painter within a painter: its code, what it was made
        with, and the tables and functions of the recipe that it names."""
        module, name = thing.__module__, thing.__qualname__
        if self.module.__dict__.get(name) is thing or (module.startswith("daedalus.") and "<" not in name):
            return self.of(thing)
        if not isinstance(thing, FunctionType) or not module.startswith(("daedalus.", RECIPE)):
            raise Odd(thing)
        names = named(thing.__code__) if module == RECIPE else set()
        if SLY & names:
            raise Odd(thing)
        held = [cell.cell_contents for cell in thing.__closure__ or ()]
        made = [compiled(thing.__code__), thing.__defaults__, thing.__kwdefaults__, vars(thing), held]
        leads = {n: self.reached(n) for n in sorted(names & self.module.__dict__.keys())}
        return fingerprint([made, leads], self.inside)

    def state(self):
        """What a block has to leave as it was: whoever comes next would find it changed only if the block did run."""
        tables = {name: self.plain(name)[0] for name in self.module.__dict__ if not name.startswith("__")}
        drawn = {"the random numbers of numpy": np.random.get_state(), "those of Python": random.getstate()}
        return tables | {name: fingerprint(value) for name, value in drawn.items()}


# ---- What a block sees


class Told(Mapping):
    """The table of a spec, for a block. Every key that is looked at is noted."""

    def __init__(self, data, note):
        self._data, self._note = data, note

    def __getitem__(self, key):
        self._note(f"spec:{key}")
        return json.loads(json.dumps(self._data[key]))  # its own copy

    def __iter__(self):
        self._note("keys:")
        return iter(self._data)

    def __len__(self):
        self._note("keys:")
        return len(self._data)


class Files:
    """`ctx.design` for a block."""

    def __init__(self, design, note):
        self._design, self._note, self.data = design, note, Told(design.data, note)

    def file(self, key):
        self._note(f"file:{key}")
        return self._design.file(key)


class View:
    """`ctx` for a block. It notes what the block reads and collects what it gives."""

    def __init__(self, ctx, name):
        self._ctx, self._name = ctx, name
        self.reads, self.pictures, self.more, self.layers = {}, {}, {}, set()
        self.coords, self.kits, self.design = ctx.coords, ctx.kits, Files(ctx.design, self._note)

    def _note(self, key):
        if key not in self.reads:
            self.reads[key] = present(self._ctx, key)

    @property
    def spec(self):
        return self.design.data

    @property
    def skeleton(self):
        self._note("skeleton:")
        return self._ctx.skeleton

    def section(self, name, trail=()):
        self._note(f"section:{name}")
        return self._ctx.section(name, trail)

    def picture(self, name, pixels):
        if name in self.pictures:
            raise ValueError(f"picture {name!r} was painted twice")
        self.pictures[name] = self._ctx.painted(pixels)
        return name

    def give(self, **values):
        """Hand out more than parts: what other blocks or the recipe need. Outside it is block["name"]."""
        self.more.update(values)

    def make(self, desc):
        return type(self._ctx).make(self, desc)

    def _make(self, desc):
        return type(self._ctx)._make(self, desc)

    def __getattr__(self, name):
        raise ValueError(
            f"block {self._name!r} asked for ctx.{name}. Do that in assemble, and hand it what it needs"
        )


def present(ctx, key):
    """The present value of something that a block read, by the name under which it was noted."""
    kind, _, name = key.partition(":")
    data = ctx.spec

    def file(name):
        known = data.get("files", {}).get(name, name) in ctx.design.files
        return digest(ctx.design.file(name)) if known else "none"

    if kind == "keys":
        return fingerprint(list(data))
    if kind == "spec":
        return fingerprint(data[name]) if name in data else "none"
    if kind == "file":
        return file(name)
    if kind == "skeleton":
        return fingerprint(ctx.skeleton)
    found, trail = [], []  # a section, those that it is based on, and the file of its rows
    while isinstance(name, str) and name not in trail:
        trail.append(name)
        rows = data.get("sections", {}).get(name)
        found.append(rows)
        name = rows.get("base") if isinstance(rows, dict) else None
        source = rows if isinstance(rows, str) else rows.get("reading") if isinstance(rows, dict) else None
        if source is not None:
            found.append(file(source))
    return fingerprint(found)


class Block(list):
    """The parts that a block gave. block["name"] is what it handed out besides."""

    name = ""
    content = ""  # tells apart everything that it gave
    more: Any = None
    again: Any = None  # makes the parts once more

    def __getitem__(self, key):
        return self.more[key] if isinstance(key, str) else super().__getitem__(key)


class Later(Block):
    """A block that another process is at, for a process that only helps. It waits when somebody asks for its content."""

    def __init__(self, ask):
        super().__init__()
        self.ask = ask

    @functools.cached_property
    def content(self):
        head, value = self.ask()
        self.extend(value["parts"])
        self.more = value["more"]
        return head["content"]

    def __getitem__(self, key):
        return self.content and super().__getitem__(key)


# ---- The ledger


class Ledger:
    """What the blocks of a character gave, in a folder. Without a folder nothing is kept, and all else is the same."""

    def __init__(self, folder=None):
        self.folder = None if folder is None else Path(folder).absolute()
        self.blocks: dict = {}  # what the record tells of every block
        self.given: dict = {}  # the blocks themselves
        self.home: dict = {}  # id of a value that a block gave: (name of the block, the value)
        self.count: dict = {}  # kind: [made, kept]
        self.drawn: dict = {}  # block: how many of its sheets were [made, kept]
        self.source: Any = None
        self.edges: list = []
        self.before: dict = {}
        self.helpers: list = []
        self.lock = threading.Lock()
        self.helped = CORES < 2  # others make blocks as well, or need not
        if self.folder is None:
            return
        self.base = fingerprint([SCHEMA, engine(), environment(), platform.processor()])
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder / "ledger.json").is_file():
            self.before = read(self.folder / "ledger.json")
            if self.before.get("schema_version") != SCHEMA:
                raise ValueError(f"{self.folder} holds no {SCHEMA}")
        elif any(self.folder.iterdir()):
            raise ValueError(f"a ledger needs a new or empty folder: {self.folder}")
        else:
            write(self.folder / "ledger.json", dict(schema_version=SCHEMA, accepted=False))

    # -- Files

    def _load(self, path, fits=None):
        """(its notes, its value), or None if there is no such entry, if it is damaged or if its notes do not fit."""
        try:
            with path.open("rb") as f:
                head = json.loads(f.readline())
                if fits and not fits(head):
                    return None
                rest = io.BytesIO(f.read())  # at once: array by array it takes four times as long
            arrays = [following(rest) for _ in range(head["arrays"])]
            if rest.read(1) or fingerprint([head["value"], arrays]) != head["content"]:
                return None
            os.utime(path)
        except (OSError, ValueError, KeyError, EOFError):
            return None
        return head, unpack(head["value"], still(arrays))

    def _save(self, path, value, **notes):
        data, arrays, value = settled(value)
        head = dict(notes, value=data, arrays=len(arrays), content=fingerprint([data, arrays]))
        with self._new(path) as f:
            f.write(json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
            for a in arrays:
                np.lib.format.write_array(f, a, allow_pickle=False)
        return head, value

    @contextmanager
    def _new(self, path):
        """A file that gets its name when it is complete, so that nobody ever reads half of one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, work = tempfile.mkstemp(dir=path.parent, prefix=".new-")
        try:
            with os.fdopen(fd, "wb") as f:
                yield f
            try:
                os.replace(work, path)
            except PermissionError:  # Windows: somebody reads the same entry just now
                if not path.is_file():
                    raise
        finally:
            Path(work).unlink(missing_ok=True)

    def _seen(self, kind, kept, name=None):
        with self.lock:
            self.count.setdefault(kind, [0, 0])[bool(kept)] += 1
            if kind == "sheets" and name:
                self.drawn.setdefault(name, [0, 0])[bool(kept)] += 1

    # -- Blocks

    def recipe(self, path, module, inputs):
        self.source = Source(path, module, inputs)

    def block(self, ctx, name, make, args, options):
        if not isinstance(name, str) or not name or any(c.isspace() or c in '\\/:*?"<>|' for c in name):
            raise ValueError(f"a block needs a short name without spaces: {name!r}")
        if name in self.blocks:
            raise ValueError(f"two blocks are called {name!r}")
        start = time.perf_counter()
        try:
            code, handed = self.source.of(make), fingerprint([args, options], self.source.of)
        except Odd as odd:
            raise ValueError(
                f"block {name!r} was handed {odd}. It takes numbers, text, tables, arrays, functions at the top of the "
                "recipe, other blocks and what they gave. Make everything else inside"
            ) from None
        needs = sorted(set(self._from([args, options])))
        args, options = still(args), still(options)

        def run():
            view, before = View(ctx, name), self.source.state()
            with keeping(self.pieces):
                parts = type(ctx)._parts(view, make(view, *args, **options) or [])
            after = self.source.state()
            if changed := sorted(k for k in {*before, *after} if before.get(k) != after.get(k)):
                raise ValueError(
                    f"block {name!r} changed {', '.join(changed)}. Whoever comes next would not see that when the block "
                    "is kept. Hand things out with ctx.give, and draw from np.random.default_rng(seed)"
                )
            files = {path: key for key, path in ctx.design.files.items()}
            layers = sorted(files[path] for path in view.layers)
            return view.reads, dict(parts=parts, more=view.more, pictures=view.pictures, layers=layers)

        def made(path=None):
            reads, value = run()
            solids = [part.sdf_ref for part in value["parts"]]
            notes: dict = dict(reads=reads, seconds=round(time.perf_counter() - start, 4))
            try:
                if path is None:
                    found = dict(notes, content=name), settled(value)[2]
                else:
                    found = self._save(path(reads), value, **notes)
            except Odd as odd:
                raise ValueError(f"block {name!r} gave {odd}, which cannot be kept") from None
            for part, solid in zip(found[1]["parts"], solids, strict=True):
                part.sdf_ref = solid
            return found

        found, fresh = None, True
        if self.folder is None:
            found = made()
        else:
            static = fingerprint([self.base, ctx.coords, code, handed])[:32]
            place = self.folder / "blocks" / name

            def fits(head):
                return all(present(ctx, key) == value for key, value in head["reads"].items())

            def kept():
                return next(
                    filter(None, (self._load(p, fits) for p in sorted(place.glob(f"{static}-*.bin")))), None
                )

            found = kept()
            fresh = found is None
            if fresh:
                self._help(ctx, name)
                found = self._turn(
                    self.folder / "turns" / f"{name}-{static}",
                    lambda: kept() or made(lambda reads: place / f"{static}-{fingerprint(reads)[:16]}.bin"),
                )
        if isinstance(found, Later):
            return found
        head, value = found
        block = Block(value["parts"])
        block.name, block.content, block.more = name, head["content"], value["more"]
        block.again = functools.cache(lambda: run()[1]["parts"])
        for key, pixels in value["pictures"].items():
            ctx.picture(key, pixels)
        ctx.layers.update(ctx.design.files[key] for key in value["layers"])
        self._seen("blocks", not fresh)
        self._came(block, name)
        self.given[name] = block
        made_of = dict(code=code, handed=handed, **head["reads"])
        self.blocks[name] = dict(
            state="made" if fresh else "kept",
            why=self._why(name, made_of) if fresh else [],
            parts=[p.part_id for p in block],
            pictures=list(value["pictures"]),
            needs=needs,
            content=block.content,
            made_of=made_of,
            maker=getattr(make, "__name__", ""),
            seconds=round(time.perf_counter() - start, 4),
            seconds_to_make=head["seconds"],
        )
        return block

    def _help(self, ctx, name):
        """Let other processes go through the same recipe if it looks as if more than this block has to be made."""
        if self.helped:
            return
        self.helped, before = True, self.before.get("blocks", {})
        for other, block in before.items() if self.before.get("base") == self.base else ():
            make = self.source.module.__dict__.get(block["maker"])
            if other != name and (make is None or self.source.of(make) != block["made_of"]["code"]):
                break
        else:
            if before:
                return
        self.helpers += beside("blocks:ahead", ctx.design.path, self.folder) or ()

    def stop(self):
        """End any helper processes that are still at the recipe, and clear half-written files."""
        while self.helpers:
            proc = self.helpers.pop()
            with suppress(OSError):
                proc.terminate()
            with suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=5)
        for path in self.folder.glob("*/**/.new-*") if self.folder else ():
            with suppress(OSError):
                path.unlink()

    def _turn(self, path, make):
        """make() as soon as no other process is at the same block."""
        while True:
            with held(path) as mine:
                if mine:
                    return make()
            time.sleep(0.05)

    def _why(self, name, made_of):
        """What is not as it was when this block was last asked for."""
        old = self.before.get("blocks", {}).get(name)
        if old is None:
            return ["new"]
        if self.before["base"] != self.base:
            return ["engine"]
        return sorted(k for k in made_of if old["made_of"].get(k) != made_of[k]) or ["lost"]

    def _came(self, block, name):
        """Remember which block parts and values came from."""
        todo = [block, *block, *block.more.values()]
        for value in todo:
            if isinstance(value, dict):
                todo += value.values()
            elif type(value) in (list, tuple):
                todo += value
            if isinstance(value, (np.ndarray, list, dict, PartMesh)):
                self.home[id(value)] = name, value  # as long as it is held, no other value gets its id

    def _from(self, value):
        """The blocks that a value came from which is handed on."""
        if found := self.home.get(id(value)):
            yield found[0]
        elif isinstance(value, np.ndarray) and value.base is not None:
            yield from self._from(value.base)
        elif type(value) in (list, tuple):
            for v in value:
                yield from self._from(v)
        elif type(value) is dict:
            yield from self._from(list(value.values()))

    # -- What comes after the blocks

    def keep(self, kind, inputs, make, name=None):
        """The result of make(), which depends on nothing but the plain values that inputs() gives. name: of the block
        that it is made for."""
        if self.folder is None:
            return make()
        try:
            path = self.folder / kind / f"{fingerprint([self.base, inputs()])[:40]}.bin"
        except Odd:  # something in it cannot be told apart, so it is made every time
            self._seen(kind, False, name)
            return make()
        found = self._load(path)
        self._seen(kind, found, name)
        return (found or self._save(path, make()))[1]

    def pieces(self, kind, items, inputs, make):
        """`crew.pieces` while a block is made. inputs may name functions and objects of the recipe. A piece is made every
        time if something in them cannot be told apart, or if they are not as before when it is done: then it leaves
        something behind that somebody may look for."""
        once = functools.cache(self.source.inside)

        def told(item, code):
            with suppress(Odd, ValueError, RecursionError):
                return fingerprint([self.base, inputs(item)], code)

        def one(item):
            key = told(item, once)
            path = self.folder / kind / f"{(key or 'none')[:40]}.bin"
            found = self._load(path) if key else None
            self._seen(kind, found)
            if found:
                return found[1]
            value = make(item)
            return self._save(path, value)[1] if key and told(item, self.source.inside) == key else value

        return together(make if self.folder is None else one, items)

    def picture(self, pixels, path):
        """Write a picture as Pillow does. To pack the pixels takes longer than to paint them."""

        def pack():
            file = io.BytesIO()
            Image.fromarray(pixels).save(file, path.suffix[1:])
            return np.frombuffer(file.getvalue(), np.uint8)

        path.write_bytes(self.keep("pictures", lambda: [pixels, path.suffix], pack).tobytes())

    def runs(self, mesh, parts):
        """[(block, parts, vertices, faces)], the last three as slices: neighbours in the figure that came from the same
        block. Without a folder all of them are one run."""
        names = [self.home.get(id(p), ("",))[0] if self.folder else "" for p in parts]
        cuts = [i for i in range(len(parts)) if not i or names[i] != names[i - 1]] + [len(parts)]
        points = np.searchsorted(mesh["part"], np.arange(len(parts) + 1))
        faces = np.searchsorted(mesh["part"][mesh["faces"][:, 0]], np.arange(len(parts) + 1))
        return [
            (names[a], slice(a, b), slice(*points[[a, b]].tolist()), slice(*faces[[a, b]].tolist()))
            for a, b in zip(cuts[:-1], cuts[1:], strict=True)
        ]

    def bind(self, mesh, parts, coords, skeleton, config):
        """`rig.bind.bind`, block by block. Nothing in it looks further than one part, so the numbers are the same."""
        made = []
        for _, p, v, f in self.runs(mesh, parts):
            own = parts[p]
            piece = dict(
                vertices=mesh["vertices"][v],
                normals=mesh["normals"][v],
                faces=mesh["faces"][f] - np.int32(v.start),
                seam=mesh["seam"][v] - np.int32(v.start),
            )
            rules = [rule(part, config) for part in own]
            solids = [isinstance(r, dict) and "seeds" in r for r in rules]

            def told(piece=piece, own=own, rules=rules, solids=solids):
                of = [self._solid(part) if ask else None for part, ask in zip(own, solids, strict=True)]
                return [
                    piece,
                    [len(part.vertices) for part in own],
                    rules,
                    of,
                    coords,
                    skeleton.names,
                    skeleton.rest,
                ]

            def make(piece=piece, own=own, solids=solids):
                asked = [self._again(part) if ask else part for part, ask in zip(own, solids, strict=True)]
                bind(piece, asked, coords, skeleton, config)
                return {k: a for k, a in piece.items() if k not in ("vertices", "normals", "faces", "seam")}

            made.append(self.keep("weights", told, make))
        for key in made[0]:  # in the order in which they stand in a file
            mesh[key] = made[0][key] if key == "weight_levels" else np.concatenate([m[key] for m in made])
        count = mesh["gradient_range"][:, 1]
        mesh["gradient_range"] = np.column_stack((np.cumsum(count) - count, count)).astype(np.int32)

    def _solid(self, part):
        """What stands for the solid of a part: the block that made it. A part without one is solved every time."""
        if id(part) not in self.home:
            return part.sdf_ref
        return [self.blocks[self.home[id(part)][0]]["made_of"], part.part_id]

    def _again(self, part):
        """A part whose solid can be asked. If it came from the folder, its block is made once more."""
        if part.sdf_ref is not SOLID:
            return part
        made = self.given[self.home[id(part)][0]].again()
        part = copy(part)
        part.sdf_ref = next(p.sdf_ref for p in made if p.part_id == part.part_id)
        return part

    def sight(self, runs):
        """`render.nearest` from one sheet for every one of these runs. Without a folder it is `render.nearest`."""
        return nearest if self.folder is None else functools.partial(gather, self.keep, runs)

    # -- The end

    def close(self, look):
        """Write down which block needs which, and make room."""
        self.stop()
        self.edges = [{"from": n, "to": k, "kind": "build"} for k, b in self.blocks.items() for n in b["needs"]]
        self.edges += self._shadows(look)
        if self.folder is not None:
            record = dict(
                schema_version=SCHEMA, base=self.base, blocks=self.blocks, edges=self.edges, accepted=False
            )
            with self._new(self.folder / "ledger.json") as f:
                f.write((canonical(record) + "\n").encode())
            self.tidy()

    def told(self):
        """What was made and what was kept: every block with its reasons, and the numbers of everything after them."""
        states = {name: " ".join([b["state"], *b["why"]]) for name, b in self.blocks.items()}
        after = {k: dict(made=made, kept=kept) for k, (made, kept) in sorted(self.count.items()) if k != "blocks"}
        drawn = {k: dict(made=made, kept=kept) for k, (made, kept) in self.drawn.items()}
        return dict(blocks=states, drawn=drawn, **after)

    def _shadows(self, look):
        """The blocks that only throw a shadow on another one. When they change, the other one is not made again."""
        home = {part: name for name, block in self.blocks.items() for part in block["parts"]}
        lights = look["lit"].get("shadow_lights", {})
        found: dict = {}
        for part, mask in zip(look["lit"]["meshes"], look["shadow_masks"], strict=True):
            for i, group in enumerate(GROUPS):
                for other in lights.get(group + "_sun", {}).get("receivers", []) if mask >> i & 1 else []:
                    if part in home and home.get(other, home[part]) != home[part]:
                        found.setdefault((home[part], home[other]), set()).add(group)
        return [
            {"from": a, "to": b, "kind": "shadow", "lights": sorted(groups, key=GROUPS.index)}
            for (a, b), groups in sorted(found.items())
        ]

    def tidy(self, room=ROOM):
        """Delete what was not asked for the longest until the rest fits. Every entry can be made again."""
        self.stop()
        rows = []
        for path in self.folder.glob("*/**/*") if self.folder else ():
            with suppress(OSError):  # another build with the same ledger may finish or delete it just now
                if path.is_file():
                    rows.append((path.stat().st_mtime, path.stat().st_size, path))
        size = sum(row[1] for row in rows)
        for _, one, path in sorted(rows, key=lambda row: row[0]):
            if size <= room:
                break
            with suppress(OSError):  # somebody reads it just now
                path.unlink()
                size -= one
        return size


class Helper(Ledger):
    """The ledger of a process that only helps. A block that somebody else makes is left to them."""

    def __init__(self, folder):
        super().__init__(folder)
        self.helped = True

    def _turn(self, path, make):
        with held(path) as mine:
            return make() if mine else Later(lambda: super(Helper, self)._turn(path, make))


def ahead(spec, folder):
    """Go through the recipe of a design and make those of its blocks that nobody is at. See `crew.beside`."""
    from .build import Assembly
    from .contract import Design
    from .coords import Coords

    design = Design.load(spec)
    Assembly(design, Coords(**design.data["coords"]), ledger=Helper(folder)).parts()


def gather(keep, runs, mesh, draws, maps, screen, near, width, height):
    """What `render.nearest` gives, laid together from one sheet for every run."""

    def one(run):
        name, _, v, f = run
        own = [
            (max(a, f.start) - f.start, min(b, f.stop) - f.start, key, cutoff)
            for a, b, key, cutoff in draws
            if a < f.stop and b > f.start
        ]
        if not own:
            return None
        piece = dict(faces=mesh["faces"][f] - np.int32(v.start), uv=mesh["uv"][v])

        def told():
            cut = [
                [a, b, cutoff, *((piece["uv"], maps[key][..., 3:]) if cutoff else ())] for a, b, key, cutoff in own
            ]
            return [screen[v], near[v], piece["faces"], width, height, cut]

        def draw():
            face, depth = nearest(piece, own, maps, screen[v], near[v], width, height)
            at = np.flatnonzero(face >= 0)
            return dict(at=at.astype(np.int32), face=face[at], depth=depth[at])

        sheet = keep("sheets", told, draw, name)
        return sheet["at"], sheet["face"] + np.int32(f.start), sheet["depth"]

    return laid(filter(None, together(one, runs)), width, height)
