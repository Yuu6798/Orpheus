"""Rest-plane derivatives of the actual quantised LBS basis, including one-ring support changes."""

import numpy as np
from scipy import sparse

from ..geometry.mesh import unit
from .skinning import LEVELS, blend


def bake(mesh):
    p, n, f = mesh["vertices"], mesh["normals"], mesh["faces"]
    joints, weights = mesh["joints"], mesh["weights"] / LEVELS
    tangent = unit(np.cross(np.eye(3)[np.argmin(abs(n), axis=1)], n))
    bitangent = np.cross(n, tangent)
    # UV copies share one differential stencil, but the separate vertices
    # of sleeve rims and other intentional creases stay disjoint.
    seam = mesh.get("seam")
    if seam is not None:
        f = seam[f]
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    src, dst = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0).T
    delta = p[dst] - p[src]
    u = (delta * tangent[src]).sum(1)
    v = (delta * bitangent[src]).sum(1)
    # Local least squares on each tangent plane. Rank-one rings use the Moore-Penrose inverse.
    gram = np.zeros((len(p), 2, 2))
    xy = np.column_stack((u, v))
    np.add.at(gram, src, xy[:, :, None] * xy[:, None, :])
    inv = np.linalg.pinv(gram, rcond=1e-8, hermitian=True)
    coef = np.einsum("ijk,ik->ij", inv[src], xy)
    rows = np.repeat(np.arange(len(p)), 4)
    matrix = sparse.csr_matrix((weights.ravel(), (rows, joints.ravel())), shape=(len(p), int(joints.max()) + 1))
    deriv = []
    extras = []
    for axis in range(2):
        step = sparse.csr_matrix((coef[:, axis], (src, dst)), shape=(len(p), len(p)))
        grad = (step - sparse.diags(np.asarray(step.sum(1)).ravel())) @ matrix
        if seam is not None:
            grad = grad[seam]
        local = np.asarray(grad[rows, joints.ravel()]).reshape(-1, 4)
        for slot in range(1, 4):
            local[np.any(joints[:, :slot] == joints[:, slot, None], axis=1), slot] = 0
        deriv.append(local)
        primary = sparse.csr_matrix((local.ravel(), (rows, joints.ravel())), shape=grad.shape)
        extras.append(grad - primary)
    # A joint may only be active at a neighbour. Keep that derivative instead of truncating to four again.
    i, k = (abs(extras[0]) + abs(extras[1]) > 1e-9).nonzero()
    if len(i):
        extra = np.column_stack([k, *[np.asarray(m[i, k]).ravel() for m in extras]])
    else:
        extra = np.empty((0, 3))
    count = np.bincount(i, minlength=len(p))
    return dict(
        tangent=tangent,
        aU=deriv[0],
        aV=deriv[1],
        gradient_extra=extra,
        gradient_range=np.column_stack((np.cumsum(count) - count, count)).astype(np.int32),
    )


def deform(mesh, transforms, corrected=True):
    """CPU reference for Transform Feedback. Orthogonalise by differentiating both tangents."""
    p, n = mesh["vertices"], mesh["normals"]
    joints, shares = mesh["joints"], mesh["weights"] / LEVELS
    deformed = blend(p, joints, shares, transforms)
    rotation = np.einsum("nk,nkij->nij", shares, transforms[joints, :3, :3])
    if not corrected:
        return deformed, unit(np.einsum("nij,nj->ni", rotation, n))
    q = np.einsum("nkij,nj->nki", transforms[joints, :3, :3], p) + transforms[joints, :3, 3]
    t = mesh["tangent"]
    i = np.repeat(np.arange(len(p)), mesh["gradient_range"][:, 1])
    extra = mesh["gradient_extra"]
    other = transforms[extra[:, 0].astype(int)]
    diff = np.einsum("nij,nj->ni", other[:, :3, :3], p[i]) + other[:, :3, 3] - deformed[i]
    result = []
    for k, (axis, slope) in enumerate(((t, mesh["aU"]), (np.cross(n, t), mesh["aV"])), 1):
        d = np.einsum("nij,nj->ni", rotation, axis) + np.einsum("nk,nki->ni", slope, q - deformed[:, None, :])
        np.add.at(d, i, extra[:, k, None] * diff)
        result.append(d)
    return deformed, unit(np.cross(*result))
