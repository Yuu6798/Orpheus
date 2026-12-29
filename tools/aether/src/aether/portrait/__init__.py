"""Optional close-up layers on posed surfaces, evaluated at one view and one instant."""

import numpy as np

from ..raster import Gaussians
from .binding import LAYERS, Binding, Landmarks
from .facets import jawline, jewels
from .fibres import fibres
from .finish import finish, strokes_on_mesh

__all__ = ["Binding", "Landmarks", "Details"]


class Details:
    """Prepare the components once for comparisons with the same posed mesh and eye."""

    def __init__(self, binding, matrices, camera):
        if not isinstance(binding, Binding):
            raise ValueError("expected a portrait binding")
        matrices = np.asarray(matrices)
        binding.validate(matrices)
        self.binding = binding
        self.camera = camera
        self.contour = jawline(binding, matrices, camera)
        self.hair, self.counts = fibres(binding, matrices, camera)
        self.stones = jewels(binding, matrices, camera)
        self.edges = strokes_on_mesh(binding, matrices)

    def apply(self, surface, base, *, layers=LAYERS):
        """The supplied Gaussians must share the original bake order."""
        active = frozenset(layers)
        if active - LAYERS:
            raise ValueError("unknown portrait layer")
        n = len(self.binding.static["mu"])
        if (
            surface.mu.shape != (n, 3)
            or surface.normal.shape != (n, 3)
            or surface.cov.shape != (n, 3, 3)
            or base.rgb.shape != (n, 3)
            or not np.array_equal(surface.mu, base.mu)
        ):
            raise ValueError("inconsistent point arrays")
        if not active:
            return base
        value = finish(self.binding, surface, self.camera, base, active, self.edges)
        for role, part in (("contour", self.contour), ("hair", self.hair), ("gem", self.stones)):
            if role in active and len(part.mu):
                value = Gaussians.join(value, part)
        return value
