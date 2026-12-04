from qtpy import QtWidgets, QtCore
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

from saenopy import Result
from saenopy.gui.common import QtShortCuts

from saenopy.gui.common.QTimeSlider import QTimeSlider
from .VTK_Toolbar import VTK_Toolbar
from .showVectorField import showVectorField2
from saenopy.gui.common.TabModule import TabModule
from saenopy.mesh_boundaries import FIXED_FACES


class CamPos:
    cam_pos_initialized = False


class TabPiv(TabModule):

    def __init__(self, parent: "BatchEvaluate"):
        super().__init__(parent)
        self.fixed_boundary_preview = (None, {})
        self._boundary_actors = []
        self._boundary_overlay_dirty = False

        with self.parent.tabs.createTab("PIV Deformations") as self.tab:
            with QtShortCuts.QVBoxLayout() as layout:
                self.label_tab = QtWidgets.QLabel(
                    "The deformations from the piv algorithm at every window where the crosscorrelation was evaluated.").addToLayout()

                with QtShortCuts.QHBoxLayout() as layout:
                    self.plotter = QtInteractor(None, auto_update=False)  # , theme=pv.themes.DocumentTheme())
                    self.tab.parent().plotter = self.plotter
                    layout.addWidget(self.plotter.interactor)

                    self.z_slider = QTimeSlider("z", self.z_slider_value_changed, "set z position",
                                                QtCore.Qt.Vertical).addToLayout()
                    self.z_slider.t_slider.valueChanged.connect(
                        lambda value: parent.shared_properties.change_property("z_slider", value, self))
                    parent.shared_properties.add_property("z_slider", self)

                self.vtk_toolbar = VTK_Toolbar(self.plotter, self.update_display, "deformation", z_slider=self.z_slider, shared_properties=self.parent.shared_properties).addToLayout()
                self.show_walls = QtWidgets.QToolButton(self.vtk_toolbar)
                self.show_walls.setText("Show walls")
                self.show_walls.setToolTip("Show or hide the fixed wall overlays in this view.")
                self.show_walls.setCheckable(True)
                self.show_walls.setChecked(True)
                self.show_walls.hide()
                self.show_walls.toggled.connect(self._set_wall_visibility)
                self.vtk_toolbar.layout().addWidget(self.show_walls)

                self.t_slider = QTimeSlider(connected=self.update_display).addToLayout()
                self.tab.parent().t_slider = self.t_slider

    def z_slider_value_changed(self):
        self.update_display()

    def checkTabEnabled(self, result: Result) -> bool:
        try:
            return self.result.mesh_piv[0] is not None
        except (AttributeError, IndexError):
            return False

    def property_changed(self, name, value):
        if name == "z_slider":
            self.z_slider.setValue(value)

    def set_fixed_boundary_preview(self, bounds, faces):
        old_bounds, old_faces = self.fixed_boundary_preview
        if faces == old_faces and np.array_equal(bounds, old_bounds):
            return
        self.fixed_boundary_preview = (bounds, faces)
        self.show_walls.setVisible(bool(faces))
        self._boundary_overlay_dirty = True
        if self.current_tab_selected:
            self._draw_fixed_boundary_preview()
        else:
            self.current_result_plotted = False

    def _set_wall_visibility(self, visible):
        for actor in self._boundary_actors:
            actor.SetVisibility(visible)
        self.plotter.render()

    def _draw_fixed_boundary_preview(self):
        self._boundary_overlay_dirty = False
        for actor in self._boundary_actors:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self._boundary_actors.clear()
        bounds, faces = self.fixed_boundary_preview
        for face, distance in faces.items():
            axis, end = FIXED_FACES[face]
            i, j = [idx for idx in range(3) if idx != axis]
            corners = np.empty((4, 3))
            corners[:, axis] = bounds[axis, end]
            corners[:, i] = bounds[i, [0, 0, 1, 1]]
            corners[:, j] = bounds[j, [0, 1, 1, 0]]
            side = "−" if end == 0 else "+"
            label = f"{face[0].upper()}{side}  {distance:g} µm"
            color = "#3e98d2"
            self._boundary_actors.extend([
                self.plotter.add_mesh(pv.PolyData(corners, [4, 0, 1, 2, 3]),
                                      color=color, opacity=0.25, show_edges=True, edge_color=color,
                                      reset_camera=False, render=False),
                self.plotter.add_point_labels(
                    corners.mean(axis=0, keepdims=True), [label], show_points=False,
                    always_visible=True, text_color="white", shape_color="#245778",
                    font_size=12, reset_camera=False, render=False),
            ])
        if faces and self.show_walls.isChecked():
            # Include walls beyond the image box while retaining the viewing angle.
            self.plotter.reset_camera(render=False)
        self._set_wall_visibility(self.show_walls.isChecked())

    def setResult(self, result: Result):
        super().setResult(result)
        if result and result.stacks and result.stacks[0]:
            self.z_slider.setRange(0, result.stacks[0].shape[2] - 1)
            self.z_slider.setValue(result.stacks[0].shape[2] // 2)

            if result.stacks[0].channels:
                value = self.vtk_toolbar.channel_select.value()
                self.vtk_toolbar.channel_select.setValues(np.arange(len(result.stacks[0].channels)), result.stacks[0].channels)
                self.vtk_toolbar.channel_select.setValue(value)
                self.vtk_toolbar.channel_select.setVisible(True)
            else:
                self.vtk_toolbar.channel_select.setValue(0)
                self.vtk_toolbar.channel_select.setVisible(False)

    def update_display(self, *, plotter=None):
        if self.current_tab_selected is False:
            self.current_result_plotted = False
            return

        if plotter is None:
            plotter = self.plotter
        cam_pos = None
        if plotter.camera_position is not None and CamPos.cam_pos_initialized is True:
            cam_pos = self.plotter.camera_position
        CamPos.cam_pos_initialized = True
        plotter.interactor.setToolTip("")
        if self.result is None:
            mesh = None
        else:
            try:
                mesh = self.result.mesh_piv[self.t_slider.value()]
            except IndexError:
                mesh = None

        if mesh is None:
            plotter.clear()
            plotter.render()
            plotter.show()
            return

        plotter.interactor.setToolTip(
            str(self.result.piv_parameters) + f"\nNodes {mesh.nodes.shape[0]}\nTets {mesh.tetrahedra.shape[0]}")

        if mesh.displacements_measured is not None:
            showVectorField2(self, mesh, "displacements_measured")

        if cam_pos is not None:
            plotter.camera_position = cam_pos
        if self._boundary_overlay_dirty:
            self._draw_fixed_boundary_preview()
