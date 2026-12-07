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
from .live_fit import displayed_solver


class CamPos:
    cam_pos_initialized = False


class TabPiv(TabModule):

    def __init__(self, parent: "BatchEvaluate"):
        super().__init__(parent)
        self.fixed_boundary_preview = (None, ())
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

                self.vtk_toolbar = VTK_Toolbar(self.plotter, self.update_display, "deformation", z_slider=self.z_slider,
                                               segmentation_controls=True,
                                               shared_properties=self.parent.shared_properties).addToLayout()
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

    def current_piv_mesh(self):
        frame = self.t_slider.value()
        meshes = self.result.mesh_piv if self.result is not None else None
        if meshes is not None and frame < len(meshes):
            return meshes[frame]
        return None

    def set_fixed_boundary_preview(self, bounds, faces):
        faces = tuple(faces)
        old_bounds, old_faces = self.fixed_boundary_preview
        if faces == old_faces and np.array_equal(bounds, old_bounds):
            return
        self.fixed_boundary_preview = (bounds, faces)
        self._boundary_overlay_dirty = True
        if self.current_tab_selected:
            self._draw_fixed_boundary_preview()
        else:
            self.current_result_plotted = False

    def _draw_fixed_boundary_preview(self):
        self._boundary_overlay_dirty = False
        for actor in self._boundary_actors:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self._boundary_actors.clear()
        bounds, faces = self.fixed_boundary_preview
        for face in faces:
            axis, end = FIXED_FACES[face]
            i, j = [idx for idx in range(3) if idx != axis]
            corners = np.empty((4, 3))
            corners[:, axis] = bounds[axis, end]
            corners[:, i] = bounds[i, [0, 0, 1, 1]]
            corners[:, j] = bounds[j, [0, 1, 1, 0]]
            self._boundary_actors.append(
                self.plotter.add_mesh(pv.PolyData(corners, [4, 0, 1, 2, 3]),
                                      color="#68b5e0", opacity=0.2, lighting=False,
                                      show_edges=True, edge_color="#68b5e0",
                                      reset_camera=False, render=False))
        if faces:
            self.plotter.reset_camera_clipping_range()
        self.plotter.render()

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
        mesh = self.current_piv_mesh()

        if mesh is None:
            self.vtk_toolbar.segmentation_view(None)
            plotter.clear()
            self._boundary_actors.clear()
            self._boundary_overlay_dirty = True
            plotter.render()
            plotter.show()
            return

        plotter.interactor.setToolTip(
            str(self.result.piv_parameters) + f"\nNodes {mesh.nodes.shape[0]}\nTets {mesh.tetrahedra.shape[0]}")

        if mesh.displacements_measured is not None:
            solver = displayed_solver(self.result, self.t_slider.value())
            segmentation_mesh = getattr(solver, "mesh", None)
            # Interpolation centers the PIV mesh before fitting. Undo that
            # translation for the FEM overlay in the measured PIV view.
            offset_um = None
            if segmentation_mesh is not None:
                offset_um = (mesh.nodes.min(axis=0) + mesh.nodes.max(axis=0)) * 0.5e6
            showVectorField2(self, mesh, "displacements_measured", segmentation_mesh=segmentation_mesh,
                             segmentation_offset_um=offset_um)

        if cam_pos is not None:
            plotter.camera_position = cam_pos
        if self._boundary_overlay_dirty:
            self._draw_fixed_boundary_preview()
