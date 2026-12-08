from types import SimpleNamespace

import numpy as np
import pytest

from saenopy import Result, Solver
from saenopy import surface_regularization as sr
from saenopy.reconstruction import _segmented_interface, add_surface_tractions, fit_result
from saenopy.surface_tractions import compute_surface_tractions
from test_release import example_result


def force_mesh(positions, forces):
    solver = Solver()
    solver.set_nodes(np.asarray(positions) * 1e-6)
    mesh = solver.mesh
    mesh.forces[:] = forces
    mesh.regularisation_mask = mesh.cell_boundary_mask = np.ones(len(positions), dtype=bool)
    return mesh


def test_open_anisotropic_plane_with_normal_and_shear_loads():
    body = np.indices((4, 5, 6))[0] < 2
    with pytest.warns(RuntimeWarning, match="OPEN"):
        vertices, faces, area = _segmented_interface(body, [2, 1, 3])
    np.testing.assert_array_equal(vertices[:, 0], 0)
    assert area == pytest.approx((4 * 2) * (5 * 3) * 1e-12, abs=1e-22)
    # Two positions through the thickness project to the same face. A fixed
    # node, a border reaction, and a regularized bulk node are excluded.
    forces = np.array([[2, -3, 0], [1, -2, 0], [50, 0, 0], [60, 0, 0], [70, 0, 0]]) * 1e-9
    mesh = force_mesh([[1, 0.4, 0.4], [-1, 0.4, 0.4], [2, 0, 0], [3, 0, 0], [4, 0, 0]], forces)
    mesh.regularisation_mask = np.array([True, True, True, False, True])
    mesh.cell_boundary_mask = np.array([True, True, True, True, False])
    mesh.movable[2] = False
    mesh.forces_border = np.full((5, 3), 9.)
    data = compute_surface_tractions(mesh, vertices, faces, 20e-6)
    expected = -forces[:2].sum(axis=0) / area
    np.testing.assert_array_equal(data["source_nodes"], [0, 1])
    assert len(np.unique(data["source_faces"])) == 1
    np.testing.assert_allclose(data["normal"], np.tile([1, 0, 0], (len(faces), 1)))
    np.testing.assert_allclose(data["traction_pa"], np.broadcast_to(expected, (len(faces), 3)))
    np.testing.assert_allclose(data["normal_traction_pa"], expected[0])
    np.testing.assert_allclose(data["tangential_traction_pa"],
                               np.broadcast_to([0, expected[1], 0], (len(faces), 3)))
    np.testing.assert_allclose(data["tangential_magnitude_pa"], expected[1])
    np.testing.assert_allclose(data["area_m2"] @ data["traction_pa"], -forces[:2].sum(axis=0))
    np.testing.assert_array_equal(mesh.forces, forces)


def test_thin_cell_does_not_spread_to_opposing_face():
    body = np.zeros((5, 6, 6), bool)
    body[2, 1:-1, 1:-1] = True
    vertices, faces, _ = _segmented_interface(body, [1, 1, 1])
    mesh = force_mesh([[0.7, 0.2, 0.3]], [[-1e-9, 0, 0]])
    data = compute_surface_tractions(mesh, vertices, faces, 100e-6)
    top = data["normal"][:, 0] == 1
    bottom = data["normal"][:, 0] == -1
    assert top.any() and bottom.any()
    assert np.isfinite(data["traction_pa"][top]).all()
    assert np.isnan(data["traction_pa"][bottom]).all()
    np.testing.assert_allclose(data["area_m2"] @ np.nan_to_num(data["traction_pa"]), [1e-9, 0, 0])


def test_degenerate_disconnected_and_out_of_support_faces():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -.01],
                         [1, 0, -.01], [0, 1, -.01], [1, 1, 0]]) * 1e-6
    faces = np.array([[0, 0, 1], [0, 1, 2], [3, 4, 5], [1, 6, 2]])
    mesh = force_mesh([[.2, .2, .05]], [[0, 0, -1e-9]])
    data = compute_surface_tractions(mesh, vertices, faces, .1e-6)
    np.testing.assert_array_equal(data["faces"], faces[1:])
    np.testing.assert_array_equal(data["patch_seed_face"], [0, -1, -1])
    np.testing.assert_allclose(data["traction_pa"][0], [0, 0, 2e3])
    assert np.isnan(data["traction_pa"][1:]).all()
    with pytest.raises(ValueError, match="nondegenerate"):
        compute_surface_tractions(mesh, vertices, faces[:1], 1e-6)


def test_fit_attaches_tractions_without_changing_force_solution_and_roundtrips(tmp_path):
    body = np.zeros((11, 12, 13), dtype=bool)
    body[1:-1, 1:-1, 1:-1] = True
    vertices, faces, area = _segmented_interface(body, [2, 2, 2])
    params = dict(surface=True, max_iterations=2)
    geometry = dict(mask=np.array([True, True, True, False]), inside=np.zeros(4, bool),
                    area_m2=area, threshold=5.)
    result = example_result()
    solver = fit_result(result, parameters=params, prepared_surface=dict(geometry, interface=(vertices, faces)))
    baseline = fit_result(example_result(), parameters=params, prepared_surface=geometry)
    np.testing.assert_array_equal(solver.mesh.forces, baseline.mesh.forces)
    np.testing.assert_array_equal(solver.mesh.displacements, baseline.mesh.displacements)
    assert solver.regularisation_parameters["internal_alpha"] == baseline.regularisation_parameters["internal_alpha"]
    data = solver.mesh.surface_tractions
    assert data is not None
    result.clear_cache(0)
    path = tmp_path / "tractions.saenopy"
    result.save(path)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["___save_version__"].item() == "1.10"
    loaded = Result.load(path)
    for key in data:
        np.testing.assert_array_equal(loaded.solvers[0].mesh.surface_tractions[key], data[key])
    fit_result(loaded, parameters=dict(surface=False))
    assert loaded.solvers[0].mesh.surface_tractions is None
    assert "surface_tractions" not in loaded.solvers[0].mesh.to_dict()
    loaded.save(path)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["___save_version__"].item() == "1.9"
        assert not any(key.startswith("solvers/0/mesh/surface_tractions") for key in archive.files)
    assert Result.load(path).solvers[0].mesh.surface_tractions is None


def test_legacy_postprocessing_reuses_saved_threshold(monkeypatch):
    result = example_result()
    solver = result.solvers[0]
    mesh = solver.mesh
    solver.regularisation_results = np.ones((1, 3))
    solver.regularisation_parameters = {"segmentation_threshold": 4.5}
    image = np.zeros((11, 12, 13), dtype=float)
    image[2:-2, 2:-2, 2:-2] = 10.

    class Stack:
        voxel_size = [1., 2., 3.]
        channels = ["cell"]

        def __getitem__(self, selection):
            return image

    stack = Stack()
    result.stacks = [stack]
    result.solve_parameters = {"seg_channel": 0}
    _, shell = sr.segment_cell(image, stack.voxel_size, threshold=4.5)
    mesh.cell_boundary_mask = sr.surface_node_mask(mesh.nodes, shell, 14., dilate_layers=1)

    def unexpected_threshold(*args, **kwargs):
        pytest.fail("a saved absolute threshold should be reused")

    monkeypatch.setattr(sr, "auto_threshold", unexpected_threshold)
    data = add_surface_tractions(result)
    assert data is mesh.surface_tractions
    mesh.cell_boundary_mask[0] = ~mesh.cell_boundary_mask[0]
    with pytest.raises(ValueError, match="saved Surface nodes"):
        add_surface_tractions(result)
    assert mesh.surface_tractions is data


@pytest.mark.parametrize(("fit_parameters", "message"), [
    ({"cancelled": True}, "completed Surface force field"),
    ({"surface_area_m2": 1.}, "saved Surface area"),
])
def test_postprocessing_rejects_cancelled_fit_or_mismatched_mask(fit_parameters, message):
    result = example_result()
    solver = result.solvers[0]
    solver.mesh.cell_boundary_mask = np.array([True, True, True, False])
    solver.regularisation_results = np.ones((1, 3))
    solver.regularisation_parameters = fit_parameters
    result.stacks = [SimpleNamespace(voxel_size=[2., 2., 2.])]
    body = np.zeros((8, 8, 8), bool)
    body[2:6, 2:6, 2:6] = True
    with pytest.raises(ValueError, match=message):
        add_surface_tractions(result, body=body)
    assert solver.mesh.surface_tractions is None
