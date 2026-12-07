import numpy as np
import pytest

import saenopy
from saenopy.get_deformations import PivMesh
from saenopy.multigrid_helper import get_scaled_mesh


def piv_grid():
    axis = np.arange(-3, 4) * 13e-6
    nodes = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return PivMesh(nodes=nodes, displacements_measured=-0.015 * nodes)


@pytest.mark.parametrize("wall_options", [{}, {"fixed_boundaries": []}])
def test_unchecked_boundaries_use_the_original_cartesian_mesh(wall_options):
    piv = piv_grid()
    params = dict(mesh_size=(80, 85, 82), element_size=13, **wall_options)
    solver = saenopy.interpolate_mesh(piv, piv.displacements_measured, params)
    points, tets = get_scaled_mesh(13e-6, 80e-6, np.array([80, 85, 82]) * 0.5e-6, [0, 0, 0], 0)
    np.testing.assert_array_equal(solver.mesh.nodes, points)
    np.testing.assert_array_equal(solver.mesh.tetrahedra, tets)
    assert solver.mesh.movable.all()
    assert solver.mesh.displacements_fixed is None


@pytest.mark.parametrize("faces", [["z_min", "x_max"], {"z_min": 239, "x_max": 32}])
def test_fixed_faces_preserve_mesh_geometry_and_survive_reload(tmp_path, faces):
    piv = piv_grid()
    params = dict(mesh_size=(82, 86, 239), element_size=13, fixed_boundaries=faces)
    solver = saenopy.interpolate_mesh(piv, piv.displacements_measured, params)
    free_solver = saenopy.interpolate_mesh(piv, piv.displacements_measured, dict(params, fixed_boundaries=[]))
    nodes = solver.mesh.nodes
    np.testing.assert_array_equal(nodes, free_solver.mesh.nodes)
    np.testing.assert_array_equal(solver.mesh.tetrahedra, free_solver.mesh.tetrahedra)
    np.testing.assert_allclose(nodes.min(axis=0) * 1e6, [-39, -39, -117])
    np.testing.assert_allclose(nodes.max(axis=0) * 1e6, [39, 39, 117])
    fixed = (nodes[:, 0] == nodes[:, 0].max()) | (nodes[:, 2] == nodes[:, 2].min())
    extension = np.abs(nodes[:, 2]) > 40e-6
    np.testing.assert_array_equal(~solver.mesh.movable, fixed)
    np.testing.assert_array_equal(solver.mesh.displacements_target[~fixed],
                                  free_solver.mesh.displacements_target[~fixed])
    np.testing.assert_allclose(solver.mesh.displacements_target[~(fixed | extension)],
                               -0.015 * nodes[~(fixed | extension)])
    assert np.isnan(solver.mesh.displacements_target[fixed | extension]).all()
    assert not solver.mesh.displacements_target_mask[fixed | extension].any()

    result = saenopy.Result(output=tmp_path / "walls.saenopy", mesh_piv=[piv],
                            mesh_parameters=params, solvers=[solver])
    result.save()
    restored = saenopy.Result.load(result.output)
    assert set(restored.mesh_parameters["fixed_boundaries"]) == set(faces)
    saved_mesh = restored.solvers[0].mesh
    np.testing.assert_array_equal(saved_mesh.displacements_fixed, solver.mesh.displacements_fixed)
    np.testing.assert_array_equal(saved_mesh.movable, solver.mesh.movable)
    np.testing.assert_array_equal(saved_mesh.displacements_target_mask, solver.mesh.displacements_target_mask)
    restored.reset_regularisation_results()
    solver = restored.solvers[0]
    np.testing.assert_array_equal(~solver.mesh.movable, fixed)
    assert not np.shares_memory(solver.mesh.displacements_fixed, saved_mesh.displacements_fixed)
    solver.set_initial_displacements(np.full_like(nodes, 1e-6))
    assert np.all(solver.mesh.displacements[fixed] == 0)


@pytest.mark.parametrize("surface", [False, True])
def test_fit_keeps_wall_fixed_and_stores_its_reaction(surface, tmp_path):
    from saenopy.reconstruction import fit_result

    piv = piv_grid()
    params = dict(mesh_size="piv", element_size=13, fixed_boundaries=["z_min"])
    solver = saenopy.interpolate_mesh(piv, piv.displacements_measured, params)
    mesh = solver.mesh
    result = saenopy.Result(output=tmp_path / "reactions.saenopy", mesh_piv=[piv],
                            mesh_parameters=params, solvers=[solver],
                            material_parameters=dict(k=8983, d_0=0.0022, lambda_s=0.0286, d_s=0.081))
    radius = np.linalg.norm(mesh.nodes, axis=1)
    geometry = dict(mask=(radius < 28e-6) & (radius > 13e-6),
                    inside=radius < 13e-6, threshold=0.5, area_m2=4 * np.pi * (20e-6) ** 2)
    fit_result(result, parameters=dict(surface=surface, max_iterations=2, alpha=1e4, solver_precision=1e-14),
               prepared_surface=geometry)
    assert np.all(mesh.displacements[~mesh.movable] == 0)
    assert np.all(mesh.forces[~mesh.movable] == 0)
    assert np.linalg.norm(mesh.forces_border[~mesh.movable]) > 0
    result.save()
    restored = saenopy.Result.load(result.output)
    np.testing.assert_array_equal(restored.solvers[0].mesh.forces_border, mesh.forces_border)
