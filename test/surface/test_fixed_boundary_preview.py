import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import numpy as np
import pytest

from test_review_gui_regressions import gui_window


pytestmark = pytest.mark.usefixtures("isolated_qt_settings")


def test_boundary_preview_tracks_toggles_and_the_applied_mesh(gui_window, tmp_path):
    from qtpy import QtWidgets
    from saenopy import Result
    from saenopy.get_deformations import PivMesh
    from saenopy.multigrid_helper import create_box_mesh

    nodes, tets = create_box_mesh(np.arange(-4, 5) * 13e-6)
    piv = PivMesh(nodes=nodes, tetrahedra=tets, displacements_measured=-0.01 * nodes)
    size = (112, 124, 260)
    result = Result(output=tmp_path / "preview.saenopy", mesh_piv=[piv],
                    mesh_parameters=dict(mesh_size=size, element_size=13, reference_stack="next"))
    gui_window.set_current_result.emit(result)
    module = gui_window.sub_module_mesh
    preview = gui_window.tab2
    assert module.boundaries_status.text() == "Off"
    module.boundaries_button.click()
    dialog = module._boundaries_dialog
    assert not dialog.isModal()
    assert set(dialog.findChildren(QtWidgets.QCheckBox)) == set(dialog.faces.values())
    assert gui_window.tabs.currentWidget() is preview.tab.parent()
    assert not preview._boundary_actors

    box = dialog.faces["z_min"]
    arrows = preview.plotter.renderer.actors["arrows"]
    camera = tuple(preview.plotter.camera_position)
    box.click()
    assert len(preview._boundary_actors) == 1
    assert preview.fixed_boundary_preview[0][2, 0] == pytest.approx(-130)
    assert preview.plotter.renderer.actors["arrows"] is arrows
    assert tuple(preview.plotter.camera_position) == camera
    assert not result.mesh_parameters_tmp.get("fixed_boundaries")
    assert result.mesh_parameters_tmp["mesh_size"] == size

    dialog.faces["x_max"].click()
    assert len(preview._boundary_actors) == 2
    box.click()
    assert len(preview._boundary_actors) == 1
    assert dialog.selected_faces() == ["x_max"]
    assert preview.plotter.renderer.actors["arrows"] is arrows
    assert tuple(preview.plotter.camera_position) == camera
    dialog.reject()
    assert not preview._boundary_actors
    assert not result.mesh_parameters_tmp.get("fixed_boundaries")
    assert module.boundaries_status.text() == "Off"

    module.boundaries_button.click()
    dialog = module._boundaries_dialog
    dialog.faces["z_min"].click()
    dialog.accept()
    assert result.mesh_parameters_tmp["fixed_boundaries"] == ["z_min"]
    assert len(preview._boundary_actors) == 1
    assert module.boundaries_status.text() == "Z− (next mesh)"
    _, code = module.get_code()
    assert "'fixed_boundaries': ['z_min']" in code
    # The pipeline passes the live settings dictionary to process().
    module.process(result, result.mesh_parameters_tmp)
    assert module.boundaries_status.text() == "Z− (applied)"
    mesh = result.solvers[0].mesh
    assert mesh.nodes[:, 2].min() == pytest.approx(-130e-6)
    fixed_nodes = ~mesh.movable
    module.boundaries_button.click()
    dialog = module._boundaries_dialog
    assert dialog.selected_faces() == ["z_min"]
    assert len(preview._boundary_actors) == 1
    dialog.faces["z_min"].click()
    assert not preview._boundary_actors
    np.testing.assert_array_equal(~mesh.movable, fixed_nodes)
    assert np.all(mesh.displacements[fixed_nodes] == 0)
    assert result.mesh_parameters["fixed_boundaries"] == ["z_min"]
    assert result.mesh_parameters["mesh_size"] == size
    dialog.reject()
    assert len(preview._boundary_actors) == 1
    assert module.boundaries_status.text() == "Z− (applied)"

    module.boundaries_button.click()
    dialog = module._boundaries_dialog
    dialog.faces["z_min"].click()
    dialog.accept()
    assert module.boundaries_status.text() == "Z− (applied) / Off (next mesh)"
    assert result.mesh_parameters["fixed_boundaries"] == ["z_min"]
    assert "fixed_boundaries" not in result.mesh_parameters_tmp
    assert len(preview._boundary_actors) == 1

    # An older file selected next should start with all boundary boxes unchecked.
    older = Result(mesh_piv=[piv], mesh_parameters=dict(mesh_size="piv", element_size=13))
    gui_window.set_current_result.emit(older)
    assert module._boundaries_dialog is None
    assert not preview._boundary_actors
    assert module.boundaries_status.text() == "Off"
    module.boundaries_button.click()
    dialog = module._boundaries_dialog
    assert not dialog.selected_faces()
    dialog.reject()


def test_preview_handles_stack_without_a_piv_field(gui_window):
    from qtpy import QtCore
    from saenopy import Result
    from saenopy.get_deformations import PivMesh
    from saenopy.multigrid_helper import create_box_mesh

    nodes, tets = create_box_mesh(np.arange(-2, 3) * 13e-6)
    piv = PivMesh(nodes=nodes, tetrahedra=tets, displacements_measured=-0.01 * nodes)
    result = Result(mesh_piv=[piv], mesh_parameters=dict(
        mesh_size="piv", element_size=13, fixed_boundaries=["z_min"]))
    gui_window.set_current_result.emit(result)
    module = gui_window.sub_module_mesh
    preview = gui_window.tab2

    # The time slider follows the image stacks. A consecutive-pair analysis
    # has one fewer displacement field than image stacks.
    with QtCore.QSignalBlocker(preview.t_slider.t_slider):
        preview.t_slider.setRange(0, 1)
        preview.t_slider.setValue(1)
    module._update_boundary_preview()
    assert not preview.fixed_boundary_preview[1]

    module.boundaries_button.click()
    assert preview.t_slider.value() == 0
    assert len(preview._boundary_actors) == 1
    module._boundaries_dialog.reject()


def test_preview_uses_the_constraints_of_each_solver_mesh(gui_window):
    from saenopy import Result, interpolate_mesh
    from saenopy.get_deformations import PivMesh
    from saenopy.multigrid_helper import create_box_mesh

    nodes, tets = create_box_mesh(np.arange(-2, 3) * 13e-6)
    piv = PivMesh(nodes=nodes, tetrahedra=tets, displacements_measured=-0.01 * nodes)
    params = dict(mesh_size="piv", element_size=13)
    with_wall = dict(params, fixed_boundaries=["z_min"])
    solvers = [interpolate_mesh(piv, piv.displacements_measured, settings)
               for settings in (with_wall, params)]
    # A partial interpolation can leave an older solver in a later frame.
    result = Result(mesh_piv=[piv, piv], mesh_parameters=with_wall, solvers=solvers)
    gui_window.set_current_result.emit(result)
    module = gui_window.sub_module_mesh
    preview = gui_window.tab2
    preview.t_slider.setRange(0, 1)
    assert module.boundaries_status.text() == "Z− (applied)"
    assert preview.fixed_boundary_preview[1] == ("z_min",)
    preview.t_slider.setValue(1)
    assert module.boundaries_status.text() == "Off (applied) / Z− (next mesh)"
    assert not preview.fixed_boundary_preview[1]
