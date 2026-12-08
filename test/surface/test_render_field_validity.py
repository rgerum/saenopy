"""Pending force fields and missing measurements must remain distinguishable."""
import importlib
from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest

from test_release import example_result
from test_review_gui_regressions import completed_parameters, gui_window, series_result

pytestmark = pytest.mark.usefixtures('isolated_qt_settings')


@pytest.mark.parametrize('nan_row', [False, True])
def test_zero_field_preserves_nan_markers_without_arrows(gui_window, nan_row):
    result = example_result()
    solver = result.solvers[0]
    solver.regularisation_results = np.ones((2, 3))
    solver.mesh.displacements[:] = 0
    # A partial NaN also represents an invalid vector, regardless of component.
    solver.mesh.displacements[0, 1] = np.nan
    if nan_row:
        solver.mesh.displacements[0] = np.nan
    viewer = gui_window.tab4
    viewer.result = result
    viewer.current_tab_selected = True
    viewer.vtk_toolbar.use_nans.setValue(True)
    with np.errstate(divide='raise', invalid='raise'):
        viewer.update_display()
    assert 'nans' in viewer.plotter.actors
    assert viewer.plotter.actors['nans'].GetMapper().GetInput().GetNumberOfPoints() == 1
    assert 'arrows' not in viewer.plotter.actors
    assert viewer.plotter.auto_value == 0

    viewer.vtk_toolbar.use_nans.setValue(False)
    viewer.update_display()
    assert 'nans' not in viewer.plotter.actors
    viewer.vtk_toolbar.use_nans.setValue(True)
    solver.mesh.displacements[:] = 0
    viewer.update_display()
    assert 'nans' not in viewer.plotter.actors
    assert 'arrows' not in viewer.plotter.actors


def test_refit_pending_frames_hide_retained_forces(gui_window, monkeypatch):
    import saenopy.reconstruction as reconstruction
    from saenopy import Solver

    module = importlib.import_module('saenopy.gui.solver.modules.TabForces')
    result = series_result(2)
    for solver in result.solvers:
        solver.regularisation_results = np.ones((2, 3))
        solver.regularisation_parameters = completed_parameters()
        solver.mesh.cell_boundary_mask = np.array([True, False, False, False])
        solver.mesh.forces[:] = 17.
    pending_displacements = result.solvers[1].mesh.displacements.copy()
    regularizer = gui_window.sub_module_regularize
    regularizer.setResult(result)
    regularizer.input_alpha.setValue(2e8, send_signal=True)
    queued, fields, centers = [], [], []
    monkeypatch.setattr(gui_window, 'addTask', lambda *args: queued.append(args))
    monkeypatch.setattr(module, 'getVectorFieldImage', lambda self: None)
    monkeypatch.setattr(module, 'showVectorField', lambda *args, **kwargs: fields.append(args[2]))
    monkeypatch.setattr(Solver, 'get_center', lambda *args, **kwargs: centers.append(True) or np.zeros(3))

    def fit(result, index, cancel_signal, **kwargs):
        assert index == 0
        solver = result.solvers[index]
        solver.regularisation_results = np.ones((2, 3))
        solver.regularisation_parameters = dict(completed_parameters(), cancelled=True)
        cancel_signal.cancel = True
        return solver

    monkeypatch.setattr(reconstruction, 'fit_result', fit)
    regularizer.start_process()
    viewer = gui_window.tab5
    viewer.result = result
    viewer.current_tab_selected = True
    viewer.vtk_toolbar.use_center.setValue(1)
    viewer.t_slider.setRange(0, 1)
    viewer.t_slider.setValue(1)
    fields.clear()
    centers.clear()
    viewer.update_display()
    assert fields == [None]  # Initial retry snapshot still owns the old forces.
    assert not centers
    assert result.solvers[1].regularisation_results is not None  # Not modified while queued.

    queued[0][0](result, queued[0][2])
    assert not result._live_fit_active
    fields.clear()
    centers.clear()
    viewer.update_display()
    assert fields == [None]
    assert not centers
    assert result.solvers[1].regularisation_results is None
    np.testing.assert_array_equal(result.solvers[1].mesh.forces, np.full((4, 3), 17.))
    np.testing.assert_array_equal(result.solvers[1].mesh.displacements, pending_displacements)
    viewer.t_slider.setValue(0)
    fields.clear()
    centers.clear()
    viewer.update_display()
    assert fields[-1] is not None  # The current cancelled field is still valid.
    assert centers


@pytest.mark.parametrize('state', ['completed', 'cancelled', 'live', 'failed'])
def test_forces_require_completed_or_current_live_evidence(gui_window, monkeypatch, state):
    from saenopy.gui.solver.modules.live_fit import solver_snapshot

    module = importlib.import_module('saenopy.gui.solver.modules.TabForces')
    result = example_result()
    solver = result.solvers[0]
    solver.mesh.forces[:] = 17.
    solver.mesh.cell_boundary_mask = np.array([True, False, False, False])
    solver.regularisation_parameters = {'cancelled': state == 'cancelled'}
    if state in ('completed', 'cancelled'):
        solver.regularisation_results = np.ones((2, 3))
    if state == 'live':
        result._live_fit_active = True
        result._live_fit_solvers = {0: solver_snapshot(solver)}
    viewer = gui_window.tab5
    viewer.result = result
    viewer.current_tab_selected = True
    fields = []
    monkeypatch.setattr(module, 'getVectorFieldImage', lambda self: None)
    monkeypatch.setattr(module, 'showVectorField', lambda *args, **kwargs: fields.append(args[2]))
    viewer.update_display()
    assert (fields[-1] is not None) == (state != 'failed')


@pytest.fixture
def traction_series():
    result = series_result(3)
    stack = SimpleNamespace(shape=(16, 16, 16), voxel_size=(1., 1., 1.), channels=["matrix"])
    result.stacks = [stack, stack, stack]
    for solver in result.solvers:
        solver.regularisation_results = np.ones((2, 3))
        solver.mesh.forces[:] = 1e-10
        solver.mesh.displacements[:] = 1e-7
    for solver in result.solvers[:2]:
        solver.mesh.cell_boundary_mask = np.array([True, True, False, False])
    result.solvers[0].mesh.cell_boundary_mask = np.array([False, True, True, False])
    result.solvers[0].mesh.surface_tractions = dict(
        vertices_m=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]) * 1e-6,
        faces=np.array([[0, 1, 2], [1, 3, 2]]),
        traction_pa=np.array([[2., 0, -3.], [np.nan, np.nan, np.nan]]),
        normal_traction_pa=np.array([-3., np.nan]), tangential_magnitude_pa=np.array([2., np.nan]),
        source_nodes=np.array([1, 2]), source_faces=np.array([0, 0]),
    )
    return result


def test_traction_view_switches_fields_and_hides_on_legacy_frame(gui_window, traction_series):
    result = traction_series
    viewer = gui_window.tab5
    toolbar = viewer.vtk_toolbar
    toolbar.show_image.setValue(0)
    toolbar.show_grid.setValue(2)
    viewer.setResult(result)
    assert viewer.t_slider.t_slider.maximum() == 2
    viewer.t_slider.setValue(0)
    viewer.current_tab_selected = True
    viewer.update_display()
    assert not toolbar.use_tractions.isHidden()
    assert toolbar.use_tractions.value() == 0
    assert not toolbar.use_surface.isHidden()
    seg_button = toolbar.use_surface.button
    seg_width = seg_button.width()
    traction_button = toolbar.use_tractions.button
    traction_width = traction_button.width()
    assert seg_button.text() == "Seg."
    assert seg_button.minimumWidth() == seg_button.maximumWidth() == seg_width
    assert traction_button.minimumWidth() == traction_button.maximumWidth() == traction_width
    assert traction_button.text() == "Forces"
    assert "surface_tractions" not in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert toolbar.use_surface.value() == 1
    assert seg_button.text() == "Seg." and seg_button.width() == seg_width
    assert "surface_nodes" not in viewer.plotter.actors
    interface = viewer.plotter.actors["segmentation_surface"].mapper.GetInput()
    assert interface.GetNumberOfCells() == 2
    np.testing.assert_allclose(interface.GetPoint(1), [1., 0., 0.])
    assert "arrows" in viewer.plotter.actors and "border" in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert toolbar.use_surface.value() == 2
    assert seg_button.text() == "Seg." and seg_button.width() == seg_width
    assert "surface_nodes" in viewer.plotter.actors
    sphere_bounds = viewer.plotter.actors["surface_nodes"].GetBounds()
    assert "segmentation_surface" not in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert toolbar.use_surface.value() == 0
    assert "segmentation_surface" not in viewer.plotter.actors
    seg_button.click()
    seg_button.click()
    for component, label, expected in (
            ("magnitude", "Traction magnitude (Pa)", np.sqrt(13)),
            ("normal", "Normal traction (Pa)", -3.),
            ("tangential", "Tangential traction (Pa)", 2.)):
        toolbar.use_tractions.button.click()
        assert traction_button.width() == traction_width
        assert traction_button.text() == "Tractions"
        assert toolbar.use_tractions.button.isChecked()
        assert list(viewer.plotter.scalar_bars.keys()) == [label]
        actor = viewer.plotter.actors["surface_tractions"]
        points = actor.GetMapper().GetInput()
        assert points.GetNumberOfCells() > 2
        np.testing.assert_allclose(actor.GetBounds(), sphere_bounds)
        np.testing.assert_allclose(points.GetPointData().GetScalars().GetTuple1(0), expected)
        opacity = np.asarray(actor.mapper.lookup_table.values)[:, -1]
        near_zero = len(opacity) // 2 if component == "normal" else 0
        assert opacity[near_zero] < 30 and opacity[-1] == 255
        if component == "normal":
            assert opacity[0] == 255
            np.testing.assert_array_equal(opacity, opacity[::-1])
            rgb = np.asarray(actor.mapper.lookup_table.values)[:, :3]
            assert np.max(rgb[near_zero]) < 100
            assert rgb[0, 2] > rgb[0, 0] and rgb[-1, 0] > rgb[-1, 2]
        assert "border" in viewer.plotter.actors
        assert "arrows" not in viewer.plotter.actors
    seg_button.click()
    assert toolbar.use_surface.value() == 0
    assert toolbar.use_tractions.value() == 3
    assert traction_button.text() == "Tractions"
    assert "arrows" not in viewer.plotter.actors
    assert list(viewer.plotter.scalar_bars.keys()) == ["Tangential traction (Pa)"]
    assert viewer.plotter.actors["surface_tractions"].mapper.lookup_table.GetNanColor()[3] == 0

    traction_button.click()
    assert traction_button.text() == "Forces"
    assert "surface_tractions" not in viewer.plotter.actors
    assert "arrows" in viewer.plotter.actors
    traction_button.click()
    assert toolbar.use_surface.value() == 1
    assert "segmentation_surface" not in viewer.plotter.actors
    actor = viewer.plotter.actors["surface_tractions"]
    traction = actor.GetMapper().GetInput().GetCellData().GetScalars()
    assert traction.GetTuple1(0) == pytest.approx(np.sqrt(13))
    assert np.isnan(traction.GetTuple1(1))
    assert actor.mapper.lookup_table.GetNanColor()[3] == pytest.approx(.14, abs=1 / 255)
    seg_button.click()
    assert toolbar.use_surface.value() == 2
    np.testing.assert_allclose(viewer.plotter.actors["surface_tractions"].GetBounds(), sphere_bounds)
    seg_button.click()
    traction_button.click()
    assert toolbar.use_surface.value() == 0
    assert list(viewer.plotter.scalar_bars.keys()) == ["Normal traction (Pa)"]
    seg_button.click()
    traction_button.click()
    assert list(viewer.plotter.scalar_bars.keys()) == ["Tangential traction (Pa)"]
    viewer.t_slider.setValue(1)
    assert toolbar.use_tractions.isHidden()
    assert not toolbar.use_surface.isHidden()
    assert "surface_tractions" not in viewer.plotter.actors
    assert toolbar.use_surface.value() == 2
    assert "surface_nodes" in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert toolbar.use_surface.value() == 0
    assert "surface_nodes" not in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert toolbar.use_surface.value() == 2
    assert "surface_nodes" in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert toolbar.use_surface.value() == 0
    assert "segmentation_surface" not in viewer.plotter.actors
    assert "border" in viewer.plotter.actors
    viewer.t_slider.setValue(2)
    assert toolbar.use_surface.isHidden() and toolbar.use_tractions.isHidden()
    assert "arrows" in viewer.plotter.actors and "border" in viewer.plotter.actors
    viewer.t_slider.setValue(0)
    assert not toolbar.use_tractions.isHidden()
    assert list(viewer.plotter.scalar_bars.keys()) == ["Tangential traction (Pa)"]
    assert "surface_tractions" in viewer.plotter.actors
    toolbar.use_tractions.button.click()
    assert "surface_tractions" not in viewer.plotter.actors
    assert not toolbar.use_tractions.button.isChecked()
    assert "border" in viewer.plotter.actors
    assert "arrows" in viewer.plotter.actors
    toolbar.use_tractions.button.click()
    viewer.setResult(result)
    assert toolbar.use_tractions.value() == 1
    assert "surface_tractions" in viewer.plotter.actors
    viewer.setResult(copy(result))
    assert toolbar.use_tractions.value() == 0
    assert "arrows" in viewer.plotter.actors and "surface_tractions" not in viewer.plotter.actors
    toolbar.use_tractions.button.click()
    assert list(viewer.plotter.scalar_bars.keys()) == ["Traction magnitude (Pa)"]
    assert "surface_tractions" in viewer.plotter.actors and "arrows" not in viewer.plotter.actors


@pytest.mark.parametrize("tab", ["tab2", "tab3", "tab4"])
def test_deformations_cycle_segmentation_from_the_solver(gui_window, traction_series, tab):
    from saenopy.get_deformations import PivMesh

    mesh = traction_series.solvers[0].mesh
    offset_um = np.array([4., 7., -3.]) if tab == "tab2" else np.zeros(3)
    if tab == "tab2":
        center = (mesh.nodes.min(axis=0) + mesh.nodes.max(axis=0)) / 2
        piv = PivMesh(nodes=mesh.nodes - center + offset_um * 1e-6,
                      tetrahedra=mesh.tetrahedra,
                      displacements_measured=mesh.displacements)
        traction_series.mesh_piv = [piv] * 3
    viewer = getattr(gui_window, tab)
    viewer.vtk_toolbar.show_image.setValue(0)
    viewer.setResult(traction_series)
    viewer.current_tab_selected = True
    viewer.t_slider.setValue(0)
    viewer.update_display()
    seg = viewer.vtk_toolbar.use_surface
    actors = viewer.plotter.actors
    assert not seg.isHidden()
    assert "arrows" in actors

    seg.button.click()
    surface = viewer.plotter.actors["segmentation_surface"]
    np.testing.assert_allclose(surface.mapper.GetInput().GetPoint(0), offset_um)
    assert surface.GetProperty().GetOpacity() == pytest.approx(.24)
    assert "surface_nodes" not in viewer.plotter.actors
    seg.button.click()
    nodes = viewer.plotter.actors["surface_nodes"]
    assert nodes.GetProperty().GetOpacity() == pytest.approx(.85)
    bounds = np.asarray(nodes.GetBounds()).reshape(3, 2)
    expected = mesh.nodes[mesh.cell_boundary_mask].mean(axis=0) * 1e6 + offset_um
    np.testing.assert_allclose(bounds.mean(axis=1), expected, atol=1e-6)
    assert "segmentation_surface" not in viewer.plotter.actors
    seg.button.click()
    assert "surface_nodes" not in viewer.plotter.actors
    assert "arrows" in viewer.plotter.actors

    viewer.t_slider.setValue(1)
    seg.button.click()
    assert "surface_nodes" in viewer.plotter.actors
    assert "segmentation_surface" not in viewer.plotter.actors
    seg.button.click()
    assert "surface_nodes" not in viewer.plotter.actors
    viewer.t_slider.setValue(2)
    assert seg.isHidden()


def test_segmentation_preview_keeps_box_with_surface_and_nodes(gui_window, traction_series):
    solver = traction_series.solvers[0]
    mesh = solver.mesh
    data = mesh.surface_tractions
    mesh._segmentation_preview = (data["vertices_m"] * 1e6, data["faces"], mesh.cell_boundary_mask)
    mesh.surface_tractions = None
    solver.regularisation_results = None
    viewer = gui_window.tab5
    toolbar = viewer.vtk_toolbar
    toolbar.show_image.setValue(0)
    toolbar.show_grid.setValue(2)
    viewer.setResult(traction_series)
    viewer.current_tab_selected = True
    viewer.update_display()

    toolbar.use_surface.button.click()
    bounds = viewer.plotter.actors["border"].GetBounds()
    assert "segmentation_surface" in viewer.plotter.actors
    toolbar.use_surface.button.click()
    assert "surface_nodes" in viewer.plotter.actors
    np.testing.assert_allclose(viewer.plotter.actors["border"].GetBounds(), bounds)


@pytest.mark.parametrize("tab", ["tab4", "tab5"])
def test_surface_display_settings_update_the_overlay(gui_window, traction_series, monkeypatch, tab):
    from qtpy import QtGui, QtWidgets

    viewer = getattr(gui_window, tab)
    toolbar = viewer.vtk_toolbar
    toolbar.show_image.setValue(0)
    viewer.setResult(traction_series)
    viewer.current_tab_selected = True
    viewer.update_display()
    toolbar.use_surface.button.click()
    initial_opacity = .14 if tab == "tab5" else .24
    assert viewer.plotter.actors["segmentation_surface"].GetProperty().GetOpacity() == initial_opacity

    toolbar.surface_opacity.slider.setValue(42)
    color = QtGui.QColor("#da8052")
    monkeypatch.setattr(QtWidgets.QColorDialog, "getColor", lambda *args: color)
    toolbar.surface_color.button.click()
    overlay = viewer.plotter.actors["segmentation_surface"].GetProperty()
    assert overlay.GetOpacity() == pytest.approx(.42)
    np.testing.assert_allclose(overlay.GetColor(), color.getRgbF()[:3])

    if tab == "tab5":
        toolbar.use_tractions.button.click()
        colors = viewer.plotter.actors["surface_tractions"].mapper.lookup_table
        np.testing.assert_allclose(colors.GetNanColor(), (*color.getRgbF()[:3], .42), atol=1 / 255)
        assert np.asarray(colors.values)[-1, -1] == 255

    viewer.t_slider.setValue(1)  # Saved mask only, with no triangulated surface.
    assert toolbar.surface_opacity.isHidden() and toolbar.surface_color.isHidden()


@pytest.mark.parametrize("geometry", ["points", "surface"])
def test_traction_color_scale_follows_manual_limit_in_pa(gui_window, traction_series, geometry):
    viewer = gui_window.tab5
    toolbar = viewer.vtk_toolbar
    toolbar.show_image.setValue(0)
    toolbar.use_log.setValue(True)
    viewer.setResult(traction_series)
    viewer.current_tab_selected = True
    toolbar.auto_scale.button.click()
    toolbar.scale_max.setValue(100., send_signal=True)
    if geometry == "points":
        toolbar.use_surface.button.click()
        toolbar.use_surface.button.click()
    toolbar.use_tractions.button.click()
    assert toolbar.traction_auto_scale.value()
    assert toolbar.traction_scale_max.isHidden() is False
    assert not toolbar.traction_scale_max.isEnabled()
    assert toolbar.scale_max.isHidden()
    magnitude = "Traction magnitude (Pa)"
    assert viewer.plotter.scalar_bars[magnitude].GetLookupTable().GetRange() == pytest.approx((0., np.sqrt(13)))

    toolbar.traction_auto_scale.button.click()
    toolbar.traction_scale_max.line_edit.setText("12")
    toolbar.traction_scale_max.line_edit.editingFinished.emit()

    for label, lower, automatic in (
            (magnitude, 0., (0., np.sqrt(13))),
            ("Normal traction (Pa)", -12., (-3., 3.)),
            ("Tangential traction (Pa)", 0., (0., 2.))):
        scale = viewer.plotter.scalar_bars[label]
        assert scale.GetLookupTable().GetRange() == pytest.approx((lower, 12.))
        toolbar.traction_auto_scale.button.click()
        scale = viewer.plotter.scalar_bars[label]
        assert scale.GetLookupTable().GetRange() == pytest.approx(automatic)
        toolbar.traction_auto_scale.button.click()
        toolbar.use_tractions.button.click()

    assert toolbar.traction_scale_max.isHidden()
    assert not toolbar.scale_max.isHidden()
    assert not toolbar.auto_scale.value() and toolbar.scale_max.value() == 100.
    toolbar.use_tractions.button.click()
    assert toolbar.traction_auto_scale.value()
    assert viewer.plotter.scalar_bars[magnitude].GetLookupTable().GetRange() == pytest.approx((0., np.sqrt(13)))
    toolbar.traction_auto_scale.button.click()
    assert viewer.plotter.scalar_bars[magnitude].GetLookupTable().GetRange() == pytest.approx((0., 12.))

    toolbar.traction_scale_max.line_edit.clear()
    toolbar.traction_scale_max.line_edit.editingFinished.emit()
    assert not toolbar.traction_auto_scale.value()
    assert viewer.plotter.scalar_bars[magnitude].GetLookupTable().GetRange() == pytest.approx((0., np.sqrt(13)))
    toolbar.traction_scale_max.line_edit.setText("8")
    toolbar.traction_scale_max.line_edit.editingFinished.emit()
    assert viewer.plotter.scalar_bars[magnitude].GetLookupTable().GetRange() == pytest.approx((0., 8.))

    toolbar.traction_scale_max.line_edit.setText("abc")
    toolbar.traction_scale_max.line_edit.editingFinished.emit()
    toolbar.use_surface.button.click()
    assert viewer.plotter.scalar_bars[magnitude].GetLookupTable().GetRange() == pytest.approx((0., np.sqrt(13)))
    toolbar.use_tractions.button.click()
    normal = "Normal traction (Pa)"
    assert viewer.plotter.scalar_bars[normal].GetLookupTable().GetRange() == pytest.approx((-3., 3.))
    toolbar.traction_scale_max.line_edit.setText("8")
    toolbar.traction_scale_max.line_edit.editingFinished.emit()
    assert viewer.plotter.scalar_bars[normal].GetLookupTable().GetRange() == pytest.approx((-8., 8.))


@pytest.mark.parametrize("log", [False, True])
def test_force_color_limit_and_arrow_size_are_independent(gui_window, traction_series, log):
    viewer = gui_window.tab5
    toolbar = viewer.vtk_toolbar
    toolbar.show_image.setValue(0)
    toolbar.use_log.setValue(log)
    viewer.setResult(traction_series)
    viewer.current_tab_selected = True
    viewer.update_display()

    actor = viewer.plotter.actors["arrows"]
    points = np.array(actor.mapper.GetInput().points, copy=True)
    automatic = actor.mapper.scalar_range[1]
    toolbar.auto_scale.button.click()
    assert toolbar.scale_max.value() == pytest.approx(10**automatic if log else automatic, rel=5e-4)
    toolbar.scale_max.setValue(10., send_signal=True)
    actor = viewer.plotter.actors["arrows"]
    assert actor.mapper.scalar_range == pytest.approx((0., 1. if log else 10.))
    np.testing.assert_array_equal(actor.mapper.GetInput().points, points)

    toolbar.arrow_scale.setValue(.5, send_signal=True)
    assert not np.array_equal(viewer.plotter.actors["arrows"].mapper.GetInput().points, points)
    toolbar.auto_scale.button.click()
    toolbar.auto_scale.button.click()
    assert toolbar.scale_max.value() == 10.


@pytest.mark.parametrize("mode, component", [(1, "magnitude"), (2, "normal"), (3, "tangential")])
def test_traction_auto_scale_and_log_colors_keep_physical_pa(gui_window, traction_series, mode, component):
    viewer = gui_window.tab5
    toolbar = viewer.vtk_toolbar
    toolbar.show_image.setValue(0)
    toolbar.use_log.setValue(False)
    data = traction_series.solvers[0].mesh.surface_tractions
    values = np.r_[np.linspace(0., 100., 101), 10000., np.nan]
    data["faces"] = np.resize(data["faces"], (len(values), 3))
    signed = values.copy()
    signed[1::2] *= -1
    data["normal_traction_pa"] = signed
    data["tangential_magnitude_pa"] = values
    data["traction_pa"] = np.column_stack((values, np.zeros((len(values), 2))))

    viewer.setResult(traction_series)
    viewer.current_tab_selected = True
    viewer.update_display()
    for _ in range(mode):
        toolbar.use_tractions.button.click()

    expected_pa = signed if component == "normal" else values
    upper = np.nanpercentile(np.abs(expected_pa), 99)
    limits = (-upper if component == "normal" else 0., upper)
    actor = viewer.plotter.actors["surface_tractions"]
    assert actor.mapper.lookup_table.scalar_range == pytest.approx(limits)
    linear = np.array(actor.mapper.lookup_table.values, copy=True)
    toolbar.use_log.checkbox.click()
    actor = viewer.plotter.actors["surface_tractions"]
    assert actor.mapper.lookup_table.scalar_range == pytest.approx(limits)
    np.testing.assert_allclose(actor.mapper.GetInput().cell_data["traction"], expected_pa)
    logarithmic = np.asarray(actor.mapper.lookup_table.values)
    assert not np.array_equal(logarithmic[:, :3], linear[:, :3])
    np.testing.assert_array_equal(logarithmic[:, 3], linear[:, 3])
    np.testing.assert_array_equal(logarithmic[[0, -1]], linear[[0, -1]])


@pytest.mark.parametrize("parallel", [False, True])
def test_fitted_and_forces_share_zoom_and_fem_box(gui_window, parallel):
    result = example_result()
    solver = result.solvers[0]
    solver.regularisation_results = np.ones((2, 3))
    solver.mesh.forces[:] = 1e-10
    fitted, forces = gui_window.tab4, gui_window.tab5
    for tab in (fitted, forces):
        tab.vtk_toolbar.show_image.setValue(0)
        tab.vtk_toolbar.show_grid.setValue(2)
        tab.setResult(result)
    gui_window.tabs.setCurrentWidget(fitted.tab.parent())
    fitted.update_display()
    camera = fitted.plotter.camera
    camera.parallel_projection = parallel
    camera.parallel_scale = 26.
    camera.view_angle = 19.
    bounds = fitted.plotter.actors["border"].GetBounds()
    position = fitted.plotter.camera_position.to_list()

    gui_window.tabs.setCurrentWidget(forces.tab.parent())
    forces.update_display()
    camera = forces.plotter.camera
    assert camera.parallel_projection == parallel
    assert camera.parallel_scale == 26.
    assert camera.view_angle == 19.
    np.testing.assert_allclose(forces.plotter.camera_position.to_list(), position)
    np.testing.assert_allclose(forces.plotter.actors["border"].GetBounds(), bounds)

    camera.parallel_scale = 43.
    camera.view_angle = 24.
    gui_window.tabs.setCurrentWidget(fitted.tab.parent())
    assert fitted.plotter.camera.parallel_scale == 43.
    assert fitted.plotter.camera.view_angle == 24.
