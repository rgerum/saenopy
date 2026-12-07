"""Axis-aligned faces for the Cartesian solver mesh."""

import numpy as np

from saenopy.multigrid_helper import get_scaling


FIXED_FACES = {
    "x_min": (0, 0), "x_max": (0, -1),
    "y_min": (1, 0), "y_max": (1, -1),
    "z_min": (2, 0), "z_max": (2, -1),
}


def node_bounds(nodes):
    return np.column_stack((nodes.min(axis=0), nodes.max(axis=0)))


def applied_fixed_faces(mesh):
    """Return full faces clamped to zero and the bounds of the saved solver mesh."""
    if mesh.displacements_fixed is None or mesh.movable is None:
        return (), None
    clamped = ~mesh.movable & np.all(mesh.displacements_fixed == 0, axis=1)
    if not np.any(clamped):
        return (), None
    nodes = mesh.nodes
    bounds = node_bounds(nodes)
    faces = tuple(face for face, (axis, end) in FIXED_FACES.items()
                  if clamped[nodes[:, axis] == bounds[axis, end]].all())
    return faces, bounds


def interpolation_mesh_scaling(piv_nodes, params):
    """Return the scaling arguments for Saenopy's regular box mesh."""
    size = params["mesh_size"]
    if isinstance(size, str) and size == "piv":
        size = np.ptp(piv_nodes, axis=0) * 1e6
    element_size = params["element_size"]
    if not np.isfinite(element_size) or element_size <= 0:
        raise ValueError("Mesh element size must be positive.")
    if np.any(np.asarray(size) < 2 * element_size):
        raise ValueError("Mesh size needs to be at least twice the element size.")

    return (element_size * 1e-6, params.get("inner_region", size[0]) * 1e-6,
            np.asarray(size) * 1e-6 / 2, [0, 0, 0], params.get("thinning_factor", 0))


def interpolation_mesh_bounds(piv_nodes, params):
    """Return the bounds of the regular interpolation mesh in metres."""
    spacing, inner, half_size, centre, thinning = interpolation_mesh_scaling(piv_nodes, params)
    axes = [get_scaling(spacing, inner, half, origin, thinning)
            for half, origin in zip(half_size, centre)]
    return np.array([[axis[0], axis[-1]] for axis in axes])
