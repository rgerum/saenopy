"""Conservative post-processing of reconstructed FEM forces on a cell interface."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def summarize_surface_tractions(data):
    """Return area-weighted mean and P95 in Pa, and integral of magnitudes in N."""
    if data is None:
        return np.nan, np.nan, np.nan
    magnitude = np.linalg.norm(data["traction_pa"], axis=1)
    area = np.asarray(data["area_m2"])
    assigned = np.isfinite(magnitude) & np.isfinite(area) & (area > 0)
    if not assigned.any():
        return np.nan, np.nan, np.nan
    magnitude, area = magnitude[assigned], area[assigned]
    integral = np.dot(magnitude, area)
    order = np.argsort(magnitude)
    cumulative = np.cumsum(area[order])
    area_total = cumulative[-1]
    percentile = magnitude[order[np.searchsorted(cumulative, .95 * area_total)]]
    return integral / area_total, percentile, integral


def _face_graph(faces, centers):
    # Connect triangles only across edges shared by exactly two faces. This
    # keeps open borders, vertex contacts and non-manifold junctions separate.
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    repeated = np.all(edges[:-1] == edges[1:], axis=1)
    pairs = np.flatnonzero(repeated & ~np.r_[False, repeated[:-1]] & ~np.r_[repeated[1:], False])
    left = order[pairs] % len(faces)
    right = order[pairs + 1] % len(faces)
    lengths = np.linalg.norm(centers[left] - centers[right], axis=1)
    return coo_matrix((np.tile(lengths, 2), (np.r_[left, right], np.r_[right, left])),
                      shape=(len(faces), len(faces))).tocsr()


def compute_surface_tractions(mesh, vertices_m, faces, element_size_m):
    """Return cell-on-gel tractions for outward-wound triangles in solver coordinates.

    Project each movable, regularized Surface node to one closest triangle.
    Sum forces from nodes that land on the same triangle. A geodesic Voronoi
    patch around each occupied triangle gives that sum its physical support
    area. Only faces within one element spacing and facing the same hemisphere
    as the seed contribute to a patch. Unassigned tractions are NaN.
    """
    from pyvista import PolyData

    vertices_m = np.asarray(vertices_m, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if not np.isfinite(element_size_m) or element_size_m <= 0:
        raise ValueError("a positive element size is required for traction patches")
    triangles = vertices_m[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(twice_area) & (twice_area > 0)
    if not valid.any():
        raise ValueError("segmentation has no nondegenerate interface triangles")
    faces = faces[valid]
    area = twice_area[valid] / 2
    normals = cross[valid] / twice_area[valid, None]
    centers = triangles[valid].mean(axis=1)

    if mesh.cell_boundary_mask is None or mesh.forces is None:
        raise ValueError("a fitted Surface force field is required")
    nodes = np.flatnonzero(mesh.cell_boundary_mask & mesh.regularisation_mask & mesh.movable)
    # Use the same cell-on-gel sign as the Forces view. The stored FEM forces
    # in mesh.forces and the excluded forces_border are left as they were.
    forces_n = -mesh.forces[nodes]
    if not len(nodes) or not np.isfinite(forces_n).all() or not np.isfinite(mesh.nodes[nodes]).all():
        raise ValueError("traction patches require finite forces and positions on active Surface nodes")

    # VTK's closest-cell query measures exact point-to-triangle distance.
    # Work in micrometres here to avoid locator tolerances on very small cells.
    surface = PolyData.from_regular_faces(vertices_m * 1e6, faces)
    seed_for_node = np.atleast_1d(surface.find_closest_cell(mesh.nodes[nodes] * 1e6))
    seeds = np.unique(seed_for_node)
    _, _, owner = dijkstra(_face_graph(faces, centers), indices=seeds,
                            min_only=True, limit=element_size_m, return_predecessors=True)
    assigned = owner >= 0
    candidates = np.flatnonzero(assigned)
    # A thin cell can have opposing sides connected by a short path around
    # its edge. Keep each patch on the side indicated by its seed normal.
    assigned[candidates] = np.sum(normals[candidates] * normals[owner[candidates]], axis=1) > 0
    owner[~assigned] = -1
    owner[seeds] = seeds
    assigned[seeds] = True

    patch_area = np.bincount(owner[assigned], weights=area[assigned], minlength=len(faces))
    patch_force = np.zeros((len(faces), 3))
    np.add.at(patch_force, seed_for_node, forces_n)
    patch = owner[assigned]
    traction = np.full((len(faces), 3), np.nan)
    traction[assigned] = patch_force[patch] / patch_area[patch, None]
    normal_traction = np.sum(traction * normals, axis=1)
    tangential = traction - normal_traction[:, None] * normals
    return dict(vertices_m=vertices_m, faces=faces, area_m2=area, normal=normals,
                traction_pa=traction, normal_traction_pa=normal_traction,
                tangential_traction_pa=tangential, tangential_magnitude_pa=np.linalg.norm(tangential, axis=1),
                patch_seed_face=owner, source_nodes=nodes, source_faces=seed_for_node)
