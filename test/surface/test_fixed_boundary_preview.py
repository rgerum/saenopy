import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import numpy as np
import pytest

from test_review_gui_regressions import gui_window


pytestmark = pytest.mark.usefixtures("isolated_qt_settings")


def test_boundary_preview_tracks_toggles_and_the_applied_mesh(gui_window, tmp_path):
    from saenopy import Result
    from saenopy.get_deformations import PivMesh
    from saenopy.multigrid_helper import create_box_mesh

    nodes, tets = create_box_mesh(np.arange(-4, 5) * 13e-6)
    piv = PivMesh(nodes=nodes, tetrahedra=tets, displacements_measured=-0.01 * nodes)
    result = Result(output=tmp_path / "preview.saenopy", mesh_piv=[piv],
                    mesh_parameters=dict(mesh_size="piv", element_size=13, reference_stack="next"))
    gui_window.set_current_result.emit(result)
    module = gui_window.sub_module_mesh
    preview = gui_window.tab2
    module.boundaries_button.click()
    assert gui_window.tabs.currentWidget() is preview.tab.parent()
    assert not preview._boundary_actors
    assert preview.show_walls.isHidden()

    box, spin = module.input_fixed_boundaries.faces["z_min"]
    box.click()
    spin.setValue(237.5)
    assert result.mesh_parameters_tmp["fixed_boundaries"] == {"z_min": 237.5}
    assert len(preview._boundary_actors) == 2
    assert "arrows" in preview.plotter.renderer.actors
    assert preview.fixed_boundary_preview[0][2, 0] == pytest.approx(-237.5)
    assert not preview.show_walls.isHidden()
    arrows = preview.plotter.renderer.actors["arrows"]
    camera = tuple(preview.plotter.camera_position)
    preview.show_walls.click()
    assert all(not actor.GetVisibility() for actor in preview._boundary_actors)
    assert preview.plotter.renderer.actors["arrows"] is arrows
    assert tuple(preview.plotter.camera_position) == camera
    assert result.mesh_parameters_tmp["fixed_boundaries"] == {"z_min": 237.5}
    preview.show_walls.click()
    assert all(actor.GetVisibility() for actor in preview._boundary_actors)
    box.click()
    assert result.mesh_parameters_tmp["fixed_boundaries"] == {}
    assert not preview._boundary_actors
    assert preview.show_walls.isHidden()
    assert "arrows" in preview.plotter.renderer.actors
    box.click()

    module.process(result, dict(result.mesh_parameters_tmp))
    mesh = result.solvers[0].mesh
    assert mesh.nodes[:, 2].min() == pytest.approx(-237.5e-6)
    fixed_nodes = ~mesh.movable
    module.boundaries_button.click()
    assert not preview.show_walls.isHidden()
    preview.show_walls.click()
    assert all(not actor.GetVisibility() for actor in preview._boundary_actors)
    np.testing.assert_array_equal(~mesh.movable, fixed_nodes)
    assert np.all(mesh.displacements[fixed_nodes] == 0)
    assert result.mesh_parameters["fixed_boundaries"] == {"z_min": 237.5}

    # An older file selected next should start with all boundary boxes unchecked.
    older = Result(mesh_piv=[piv], mesh_parameters=dict(mesh_size="piv", element_size=13))
    gui_window.set_current_result.emit(older)
    assert not box.isChecked()
    assert not preview._boundary_actors
