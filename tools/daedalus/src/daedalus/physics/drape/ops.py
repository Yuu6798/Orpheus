"""Keep native specialization local to a caller. The default runs plain Python."""

from collections.abc import Callable
from typing import NamedTuple

from .barriers import collision, inertia, response
from .cells import triangles
from .fabric import diffusion, impulses, stretch
from .panels import columns, levers


class Kernels(NamedTuple):
    """The same call graph, with no global mutation between jobs."""

    lbs: Callable
    hash_triangles: Callable
    test_point: Callable
    witnesses: Callable
    project_chain: Callable
    project_all: Callable
    cost: Callable
    trial: Callable
    bank_project: Callable
    edges: Callable
    risks: Callable
    inspect_faces: Callable
    correction: Callable
    tension: Callable
    constrain: Callable
    add_forces: Callable
    moving: Callable
    diffuse: Callable
    linear_contact: Callable
    forward: Callable


def identity(function):
    return function


def build(specialize=identity) -> Kernels:
    """Bind leaves before callers so compiled paths never re-enter Python."""
    lbs, hash_triangles, test_point, witnesses = triangles(specialize)
    project_chain, project_all = collision(specialize)
    cost = response(specialize, project_chain)
    trial = inertia(specialize)
    bank_project, edges, risks = columns(specialize, project_chain, test_point)
    inspect_faces, correction = impulses(specialize, test_point)
    tension, constrain = stretch(specialize)
    add_forces, moving, diffuse = diffusion(specialize)
    linear_contact, forward = levers(specialize)
    return Kernels(
        lbs,
        hash_triangles,
        test_point,
        witnesses,
        project_chain,
        project_all,
        cost,
        trial,
        bank_project,
        edges,
        risks,
        inspect_faces,
        correction,
        tension,
        constrain,
        add_forces,
        moving,
        diffuse,
        linear_contact,
        forward,
    )
