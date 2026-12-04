"""Axis-aligned faces for the Cartesian solver mesh."""

import numpy as np

from saenopy.multigrid_helper import get_scaling


FIXED_FACES = {
    "x_min": (0, 0), "x_max": (0, -1),
    "y_min": (1, 0), "y_max": (1, -1),
    "z_min": (2, 0), "z_max": (2, -1),
}


def _place_end(axis, end, position):
    """Set one end exactly, grading added layers away from the original mesh."""
    if end == 0:
        return -_place_end(-axis[::-1], -1, -position)[::-1]

    gap = position - axis[-1]
    index = np.clip(np.searchsorted(axis, position), 1, len(axis) - 1)
    spacing = axis[index] - axis[index - 1]
    if gap < spacing / 2:
        # Replace a nearby end plane instead of creating a thin cell.
        return np.append(axis[axis <= position - spacing / 2], position)

    growth = 1.35
    layer_count = max(1, int(np.ceil(np.log1p(gap * (growth - 1) / spacing) / np.log(growth))))
    widths = growth ** np.arange(layer_count)
    added = axis[-1] + np.cumsum(widths / widths.sum() * gap)
    added[-1] = position
    return np.concatenate((axis, added))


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


def interpolation_mesh_axes(piv_nodes, params):
    """Return solver axes in metres, centred on the PIV bounding box.

    `fixed_boundaries` maps each fixed face to a distance from the PIV centre
    in micrometres. Other faces use the regular Saenopy mesh sizing.
    """
    spacing, inner, half_size, centre, thinning = interpolation_mesh_scaling(piv_nodes, params)
    axes = [get_scaling(spacing, inner, half, origin, thinning) for half, origin in zip(half_size, centre)]
    for face, distance_um in (params.get("fixed_boundaries") or {}).items():
        if face not in FIXED_FACES:
            raise ValueError(f"Unknown fixed face: {face}.")
        if not np.isfinite(distance_um) or distance_um < 0:
            raise ValueError("Fixed boundary distance must be finite and nonnegative.")
        axis_index, end = FIXED_FACES[face]
        position = distance_um * 1e-6 * (-1 if end == 0 else 1)
        axis = axes[axis_index]
        if len(axis) < 2:
            raise ValueError("Fixed boundaries leave too few mesh planes.")
        axes[axis_index] = _place_end(axis, end, position)

    if params.get("fixed_boundaries") and any(len(axis) < 2 for axis in axes):
        raise ValueError("Fixed boundaries leave too few mesh planes.")
    return axes
