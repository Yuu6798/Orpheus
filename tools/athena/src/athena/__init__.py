"""Deterministic action choreography for Orpheus: dashes, landings, sword and spear work, and hits."""

from .score import ActionScore, ActorTrack
from .weapons import WeaponSpec

__version__ = "0.2.0"
__all__ = ["ActionScore", "ActorTrack", "WeaponSpec", "__version__"]
