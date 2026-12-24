"""Dances from a written sheet: steps, trunk, arms with weight, and a body that stays in balance.

    dance.json --sheet.compiled--> rows for the engine --solve.choreograph--> Motion --retarget--> character

``sheet`` and ``poses`` are what a choreographer writes with, ``sample`` is a finished sheet, ``solve`` lists the
calculation in its order. ``docs/terpsichore-dance.md`` tells how a dance is made with it.
"""

from .character import Character, neutral_bind
from .sheet import compiled
from .solve import Dance


def cast(body, bind=None, profile=None, notes=None):
    """The character who dances. Without a bind pose it is Terpsichore's own dancer in plain shoes."""
    if bind is None and (profile or notes):
        raise ValueError("a profile or a character file needs the bind pose it belongs to")
    return Character(body, neutral_bind(body) if bind is None else bind, profile or {}, notes)


def rehearse(sheet, who, fps):
    """The dance of a sheet, ready to be planned (``Dance.planned``) or finished (``Dance.solve``)."""
    return Dance(compiled(sheet, who), who, fps)
