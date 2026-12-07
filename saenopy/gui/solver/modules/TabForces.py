from qtpy import QtCore, QtWidgets
import numpy as np
from pyvistaqt import QtInteractor

from saenopy import Result
from saenopy.gui.common import QtShortCuts

from saenopy.gui.common.QTimeSlider import QTimeSlider
from saenopy.gui.common.TabModule import TabModule
from .VTK_Toolbar import VTK_Toolbar
from .showVectorField import showVectorField, getVectorFieldImage
from .DeformationDetector import CamPos
from .live_fit import displayed_solver, live_fit_available, fit_status_label

import matplotlib.ticker as ticker

TRACTION_COMPONENTS = (None, "magnitude", "normal", "tangential")


class OmitLast30PercentLocator(ticker.AutoLocator):
    def __call__(self):
        ticks = super(OmitLast30PercentLocator, self).__call__()
        # Safely fetch the axis limits without modifying them
        lim = self.axis.get_view_interval()
        cutoff = lim[0] + (lim[1] - lim[0]) * 0.7
        return [t for t in ticks if t < cutoff]


class TabForces(TabModule):
    field_description = "The fitted regularized forces."
    pipeline_name = "fit forces"
    iteration_finished = QtCore.Signal(object, object, int, int)

    def __init__(self, parent: "BatchEvaluate"):
        super().__init__(parent)

        with self.parent.tabs.createTab("Forces") as self.tab:
            with QtShortCuts.QVBoxLayout() as layout:
                self.label_tab = QtWidgets.QLabel(self.field_description).addToLayout()
                self.label_tab.setWordWrap(True)

                with QtShortCuts.QHBoxLayout() as layout:
                    self.plotter = QtInteractor(None, auto_update=False)  # , theme=pv.themes.DocumentTheme())
                    self.tab.parent().plotter = self.plotter
                    layout.addWidget(self.plotter.interactor)

                    self.z_slider = QTimeSlider("z", self.z_slider_value_changed, "set z position",
                                                QtCore.Qt.Vertical).addToLayout()
                    self.z_slider.t_slider.valueChanged.connect(
                        lambda value: parent.shared_properties.change_property("z_slider", value, self))
                    parent.shared_properties.add_property("z_slider", self)

                self.vtk_toolbar = VTK_Toolbar(self.plotter, self.update_display, center=True,
                                               shared_properties=self.parent.shared_properties,
                                               traction_controls=True).addToLayout()
                self.t_slider = QTimeSlider(connected=self.update_display).addToLayout()
                self.tab.parent().t_slider = self.t_slider
                self.parent.t_slider = self.t_slider
                self.vtk_toolbar.use_tractions.button.clicked.connect(self._traction_mode_clicked)

    def _traction_mode_clicked(self):
        if self.vtk_toolbar.use_tractions.value() == 1 and self.vtk_toolbar.use_surface.value() == 0:
            self.vtk_toolbar.use_surface.setValue(1)
        self.update_display()

    def z_slider_value_changed(self):
        self.update_display()

    def checkTabEnabled(self, result: Result) -> bool:
        return any(self.frame_available(result, frame)
                   for frame in range(len(getattr(result, "solvers", None) or [])))

    def frame_available(self, result, frame):
        if getattr(result, "_live_fit_active", False):
            return live_fit_available(result, frame)
        solver = displayed_solver(result, frame)
        mesh = getattr(solver, "mesh", None)
        return (getattr(solver, "regularisation_results", None) is not None
                or getattr(solver, "relrec", None) is not None
                or getattr(mesh, "_segmentation_preview", None) is not None
                or getattr(mesh, "cell_boundary_mask", None) is not None)

    def property_changed(self, name, value):
        if name == "z_slider":
            self.z_slider.setValue(value)

    def update_fit_status(self):
        self.label_tab.setText(fit_status_label(self.result, self.field_description, self.t_slider.value()))

    def resultChanged(self, result: Result):
        if result is self.result:
            self.update_fit_status()
        super().resultChanged(result)

    def setResult(self, result: Result):
        if result is not self.result:
            self.vtk_toolbar.use_tractions.setValue(0)
        super().setResult(result)
        self.update_fit_status()
        if result and result.stacks and result.stacks[0]:
            self.z_slider.setRange(0, result.stacks[0].shape[2] - 1)
            self.z_slider.setValue(self.result.stacks[0].shape[2] // 2)

            if result.stacks[0].channels:
                self.vtk_toolbar.channel_select.setValues(np.arange(len(result.stacks[0].channels)),
                                                          result.stacks[0].channels)
                self.vtk_toolbar.channel_select.setVisible(True)
            else:
                self.vtk_toolbar.channel_select.setValue(0)
                self.vtk_toolbar.channel_select.setVisible(False)

    def update_display(self):
        self.update_fit_status()
        if self.current_tab_selected is False:
            self.current_result_plotted = False
            return

        available = self.frame_available(self.result, self.t_slider.value())
        M = displayed_solver(self.result, self.t_slider.value()) if available else None
        mesh = getattr(M, "mesh", None)
        traction_data = getattr(mesh, "surface_tractions", None)
        has_tractions = traction_data is not None and M.regularisation_results is not None
        toolbar = self.vtk_toolbar
        segmentation_view = toolbar.segmentation_view(mesh)
        toolbar.use_tractions.setVisible(has_tractions)
        traction_component = TRACTION_COMPONENTS[toolbar.use_tractions.value()] if has_tractions else None
        show_tractions = traction_component is not None
        toolbar.set_traction_scale_visible(show_tractions)
        if M is not None:
            cam_pos = None
            if self.plotter.camera_position is not None and CamPos.cam_pos_initialized is True:
                cam_pos = self.plotter.camera_position
            CamPos.cam_pos_initialized = True
            # Pending refits retain fields for warm starts, not for display as
            # current forces. Live snapshots can precede the first fit record.
            has_fit = (M.regularisation_results is not None
                       or (getattr(self.result, "_live_fit_active", False)
                           and M.regularisation_parameters is not None))
            self.plotter.interactor.setToolTip(
                str(self.result.solve_parameters) + f"\nNodes {mesh.nodes.shape[0]}\nTets {mesh.tetrahedra.shape[0]}")
            center = None
            center_color = "m"
            choice = self.vtk_toolbar.use_center.value() if has_fit else 0
            try:
                if choice == 1 and np.any(mesh.forces):
                    center = M.get_center(mode="Force")
                if choice == 2 and np.any(mesh.displacements):
                    center = M.get_center(mode="Deformation")
                    center_color = "c"
            except np.linalg.LinAlgError:
                # The initial field may not define a unique centre yet.
                center = None
            display_image = getVectorFieldImage(self)
            if len(self.result.stacks):
                stack_shape = np.array(self.result.stacks[0].shape[:3]) * np.array(self.result.stacks[0].voxel_size)
            else:
                stack_shape = None

            # Are there any forces yet? If not we are in "segmentation preview" mode:
            # only the segmented surface is shown (drawing a zero vector field would
            # divide by zero when the glyphs are auto-scaled).
            has_forces = False
            if has_fit and not show_tractions and M.mesh.forces is not None:
                fmag = np.linalg.norm(M.mesh.forces, axis=1)
                has_forces = bool(np.any(np.isfinite(fmag)) and np.nanmax(fmag) > 0)

            segmentation_style = toolbar.segmentation_style()
            if has_forces:
                if M.mesh.regularisation_mask is not None:
                    f = -M.mesh.forces * M.mesh.regularisation_mask[:, None]
                else:
                    f = -M.mesh.forces

                showVectorField(self.plotter, M.mesh, f, "forces", center=center, center_color=center_color,
                                factor=0.12 * self.vtk_toolbar.arrow_scale.value(),
                                colormap=self.vtk_toolbar.colormap_chooser.value(),
                                colormap2=self.vtk_toolbar.colormap_chooser2.value(),
                                scalebar_max=self.vtk_toolbar.getScaleMax(), show_nan=self.vtk_toolbar.use_nans.value(),
                                display_image=display_image, show_grid=self.vtk_toolbar.show_grid.value(),
                                stack_shape=stack_shape, log_scale=self.vtk_toolbar.use_log.value(),
                                segmentation_view=segmentation_view, **segmentation_style)
            else:
                mesh_bounds = None
                if show_tractions or segmentation_view != "off":
                    mesh_bounds = (mesh.nodes.min(axis=0) * 1e6, mesh.nodes.max(axis=0) * 1e6)
                traction_max = (toolbar.traction_scale_max.value()
                                if show_tractions and not toolbar.traction_auto_scale.value() else None)
                showVectorField(self.plotter, M.mesh, None, "forces",
                                display_image=display_image,
                                colormap2=self.vtk_toolbar.colormap_chooser2.value(),
                                show_grid=self.vtk_toolbar.show_grid.value(),
                                stack_shape=stack_shape, stack_min_max=mesh_bounds, segmentation_view=segmentation_view,
                                scalebar_max=traction_max, log_scale=toolbar.use_log.value(),
                                traction_component=traction_component,
                                traction_on_nodes=segmentation_view == "points", **segmentation_style)
            if cam_pos is not None:
                self.plotter.camera_position = cam_pos
        else:
            self.plotter.interactor.setToolTip("")
            self.plotter.clear()
            self.plotter.render()
