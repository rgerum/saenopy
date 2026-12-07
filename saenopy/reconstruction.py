"""Shared reconstruction entry points for the GUI, exported Python and sweeps."""
from __future__ import annotations

import numpy as np

from . import physical_regularization as pr
from . import surface_regularization as sr
from .materials import SemiAffineFiberMaterial
from .surface_tractions import compute_surface_tractions


def segment_with_params(result, index, params, *, threshold=None):
    """Segment this frame, normally recomputing its threshold after smoothing.

    Time series share settings, not masks or absolute intensity thresholds.
    """
    stack = result.stacks[index]
    selection = params.get("seg_channel", sr.DEFAULT_SEG_CHANNEL)
    stacks = result.stacks
    if isinstance(selection, str) and selection.startswith("local:"):
        from .image_sources import get_image_source
        stack = get_image_source(result, selection, index)
        stacks = [get_image_source(result, selection, frame) for frame in range(len(result.stacks))]
        selection = 0
    try:
        channel = int(selection)
        if float(selection) != channel or channel < 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise sr.SegmentationError("Cell channel must be a nonnegative integer index.") from exc
    # Check channel metadata for the whole series before any expensive image work.
    # A shared dropdown selection must refer to the same stain at every frame.
    expected_channels = getattr(stacks[0], "channels", None)
    for frame, current in enumerate(stacks):
        channels = getattr(current, "channels", None)
        if channels is not None:
            if channel >= len(channels):
                raise sr.SegmentationError(
                    f"Cell channel index {channel} is missing at time step {frame + 1}. "
                    "Select a channel available throughout the series.")
            if expected_channels is not None and channels[channel] != expected_channels[channel]:
                raise sr.SegmentationError(
                    f"Cell channel index {channel} refers to a different channel at time step {frame + 1}. "
                    "Use the same channel order throughout the series.")
    try:
        image = np.asarray(stack[:, :, 0, :, channel])
    except IndexError as exc:
        raise sr.SegmentationError(
            f"Cell channel index {channel} is unavailable at time step {index + 1}.") from exc
    smooth = 2.0  # Exact historical pixel sigma unless explicitly enabled.
    try:
        sigma_um = float(params.get("seg_smoothing_sigma_um", sr.DEFAULT_SMOOTHING_SIGMA_UM))
    except (TypeError, ValueError) as exc:
        raise sr.SegmentationError("Surface smoothing must be numeric (µm).") from exc
    if not np.isfinite(sigma_um) or sigma_um < 0:
        raise sr.SegmentationError("Surface smoothing must be finite and nonnegative (µm).")
    if sigma_um > 0:
        smooth = sr.smoothing_sigma_voxels(sigma_um, stack.voxel_size)
    if threshold is None:
        threshold = sr.auto_threshold(
            image, method=params.get("seg_threshold_method", sr.DEFAULT_THRESHOLD_METHOD),
            factor=float(params.get("seg_threshold_factor", sr.DEFAULT_THRESHOLD_FACTOR)), smooth=smooth)
    body, shell = sr.segment_cell(
        image, stack.voxel_size, threshold=threshold, smooth=smooth,
        fill_xy_holes=sigma_um > 0)
    return stack, image, body, shell, threshold


def segmented_surface_area(body, voxel_size):
    """Area in m² of the observed marching-cubes cell/gel interface (YXZ).

    Voxel sizes are XYZ in micrometres. A body touching the image edge is
    reported as open; no artificial end cap or missing surface is added.
    """
    return _segmented_interface(body, voxel_size)[2]


def _segmented_interface(body, voxel_size):
    """Return centered solver-space vertices, outward faces, and legacy area."""
    from skimage.measure import marching_cubes, mesh_surface_area
    body = np.asarray(body, dtype=bool)
    if body.ndim != 3 or not np.any(body):
        raise ValueError("segmentation must be a nonempty 3D body")
    if any(np.any(np.take(body, [0, -1], axis=axis)) for axis in range(3)):
        import warnings
        warnings.warn("Cell segmentation touches the image boundary: normalizing to the observed OPEN interface only; no end caps added.",
                      RuntimeWarning, stacklevel=2)
    voxel = np.asarray(voxel_size, dtype=float)
    if voxel.shape != (3,) or not np.all(np.isfinite(voxel)) or np.any(voxel <= 0):
        raise ValueError("voxel_size must contain three positive finite values")
    spacing_m = voxel[[1, 0, 2]] * 1e-6
    vertices, triangles, _, _ = marching_cubes(body.astype(np.float32), level=0.5, spacing=tuple(spacing_m))
    # Keep the original area arithmetic for force regularization. Reverse
    # the default scikit-image winding for outward normals in solver YXZ.
    area = float(mesh_surface_area(vertices, triangles))
    return vertices - (np.asarray(body.shape) - 1) / 2 * spacing_m, triangles[:, ::-1], area


def add_surface_tractions(result, index=0, *, body=None):
    """Attach tractions to an existing Surface fit without running the solver.

    Supply the original YXZ segmentation mask when available. Otherwise
    replay it using the saved parameters, threshold and source image for this
    frame, and check its node selection against the fit.
    Use ``result.save(new_path)`` to write a copy with the added fields.
    """
    solver = result.solvers[index]
    if (solver is None or solver.mesh.cell_boundary_mask is None or solver.regularisation_results is None
            or (solver.regularisation_parameters or {}).get("cancelled", False)):
        raise ValueError("a completed Surface force field is required")
    mesh = solver.mesh
    params = result.solve_parameters or {}
    fit_params = solver.regularisation_parameters or {}
    element_size_um = float(result.mesh_parameters["element_size"])
    if body is None:
        stack, _, body, shell, _ = segment_with_params(
            result, index, params, threshold=fit_params.get("segmentation_threshold"))
        active = mesh.regularisation_mask & mesh.movable
        replayed = sr.surface_node_mask(mesh.nodes, shell, element_size_um,
                                       dilate_layers=int(params.get("seg_dilate_layers", 1)))
        if not np.array_equal(replayed & active, mesh.cell_boundary_mask & active):
            raise ValueError("replayed segmentation differs from the saved Surface nodes; supply the original mask")
    else:
        stack = result.stacks[index]
        selection = params.get("seg_channel")
        if isinstance(selection, str) and selection.startswith("local:"):
            from .image_sources import get_image_source
            stack = get_image_source(result, selection, index)
    vertices, faces, area = _segmented_interface(body, stack.voxel_size)
    saved_area = fit_params.get("surface_area_m2")
    if saved_area is not None and not np.isclose(area, saved_area, rtol=2e-8, atol=0.):
        raise ValueError("segmentation area differs from the saved Surface area; supply the original mask")
    mesh.surface_tractions = compute_surface_tractions(mesh, vertices, faces, element_size_um * 1e-6)
    return mesh.surface_tractions


def prepare_surface(result, index=0, parameters=None, *, include_piv=False):
    """Compute segmentation and masks once, without modifying the solver."""
    params = dict(result.solve_parameters or {})
    params.update(parameters or {})
    stack, image, body, shell, threshold = segment_with_params(result, index, params)
    solver = result.solvers[index]
    mask = sr.surface_node_mask(
        solver.mesh.nodes, shell, float(result.mesh_parameters["element_size"]),
        dilate_layers=int(params.get("seg_dilate_layers", 1)))
    mask &= solver.mesh.regularisation_mask & solver.mesh.movable
    if not mask.any():
        raise ValueError("segmentation selected no active surface nodes")
    vertices, faces, area = _segmented_interface(body, stack.voxel_size)
    geometry = dict(mask=mask, inside=sr.inside_cell_mask(
        solver.mesh.nodes, body, stack.voxel_size, image.shape),
        area_m2=area, threshold=float(threshold), interface=(vertices, faces),
        open_surface=any(np.any(np.take(body, [0, -1], axis=axis)) for axis in range(3)))
    if include_piv:
        nodes = result.mesh_piv[index].nodes
        nodes = nodes - (nodes.max(axis=0) + nodes.min(axis=0)) / 2
        geometry["piv_nodes"] = nodes
        geometry["piv_inside"] = sr.inside_cell_mask(nodes, body, stack.voxel_size, image.shape)
    return geometry


def fit_result(result, index=0, *, parameters=None, material_parameters=None,
               prepared_surface=None, callback=None, cancel_signal=None,
               verbose=False, resume=False):
    """Fit one existing interpolated solver; does not save or clear its cache.

    Missing ``physical_normalization`` retains the legacy behavior. New GUI
    analyses set it explicitly. For a fair A/B fit, set
    ``exclude_cell_interior=True`` in BOTH modes and reuse ``prepared_surface``.
    ``resume=True`` retains the current displacement field, bypassing
    ``prev_t_as_start``. It starts a new iteration budget and diagnostic history
    from that field; it does not restore an interrupted inner CG solve.
    """
    params = dict(result.solve_parameters or {})
    params.update(parameters or {})
    for obsolete in ("surface_area_method", "cg_maxiter_factor"):
        params.pop(obsolete, None)
    if params.get("surface", False):
        params["physical_normalization"] = True
    params.setdefault("alpha_reference_element_size_um", pr.DEFAULT_REFERENCE_ELEMENT_SIZE_UM)
    params.setdefault("scaling_exponent", pr.DEFAULT_SCALING_EXPONENT)
    params.setdefault("surface_min_iterations", sr.DEFAULT_MIN_ITERATIONS)
    params.setdefault("solver_precision", 1e-18)
    # Remove unreleased experimental controls when refitting saved V9/V10 results.
    params.pop("stop_on_stagnation", None)
    params.pop("max_time_seconds", None)
    material = dict(result.material_parameters or {})
    material.update(material_parameters or {})
    material = {key: None if value == "None" else value for key, value in material.items()}
    solver = result.solvers[index]
    # A segmentation failure must leave an existing completed fit untouched.
    surface = bool(params.get("surface", False))
    geometry = None
    if surface or params.get("exclude_cell_interior", False):
        geometry = prepared_surface if prepared_surface is not None else prepare_surface(result, index, params)
    pr.reset_solver(solver)
    solver.mesh.cell_boundary_mask = None
    solver.mesh.surface_tractions = None
    # A vector target needs all three finite components. Partial NaNs would
    # otherwise enter the linear system and invalidate the entire force field.
    solver.mesh.displacements_target_mask = np.all(
        np.isfinite(solver.mesh.displacements_target), axis=1)
    solver.set_material_model(SemiAffineFiberMaterial(
        material["k"], material["d_0"], material["lambda_s"], material["d_s"]))
    if params.get("prev_t_as_start", False) and not resume:
        if index > 0:
            previous = result.solvers[index - 1].mesh
            if not np.array_equal(previous.nodes, solver.mesh.nodes):
                raise ValueError("previous time step has a different mesh; disable prev_t_as_start")
            solver.set_initial_displacements(previous.displacements)
        elif len(result.solvers) == 1:
            solver.set_initial_displacements(np.where(
                solver.mesh.displacements_target_mask[:, None], solver.mesh.displacements_target, 0.))
    if geometry is not None:
        sr.drop_targets(solver, geometry["inside"])
    if surface:
        sr.set_surface_regularization(solver, geometry["mask"])
    kwargs = dict(step_size=float(params.get("step_size", 0.2)),
                  solver_precision=float(params["solver_precision"]),
                  max_iterations=int(params.get("max_iterations", 300)),
                  rel_conv_crit=float(params.get("rel_conv_crit", 0.01)),
                  callback=callback, cancel_signal=cancel_signal, verbose=verbose)
    if surface:
        kwargs["i_min"] = min(int(params["surface_min_iterations"]), kwargs["max_iterations"])
    if params.get("physical_normalization", False):
        pr.solve_regularized(
            solver, alpha=float(params.get("alpha", 1e10)),
            element_size_um=float(result.mesh_parameters["element_size"]),
            surface_mask=geometry["mask"] if surface else None,
            surface_area_m2=geometry["area_m2"] if surface else None,
            reference_element_size_um=float(params["alpha_reference_element_size_um"]),
            exponent=float(params["scaling_exponent"]), **kwargs)
    else:
        solver.solve_regularized(alpha=float(params.get("alpha", 1e10)), **kwargs)
    result.solve_parameters = params
    result.material_parameters = material
    if geometry is not None:
        solver.regularisation_parameters["segmentation_threshold"] = geometry["threshold"]
        solver.regularisation_parameters["surface_is_open"] = bool(geometry.get("open_surface", False))
    solver.regularisation_parameters["surface_min_iterations"] = kwargs.get("i_min", 12)
    if surface and "interface" in geometry and not solver.regularisation_parameters.get("cancelled", False):
        try:
            solver.mesh.surface_tractions = compute_surface_tractions(
                solver.mesh, *geometry["interface"], float(result.mesh_parameters["element_size"]) * 1e-6)
        except ValueError as error:
            import warnings
            warnings.warn(f"Surface tractions unavailable: {error}", RuntimeWarning, stacklevel=2)
    return solver
