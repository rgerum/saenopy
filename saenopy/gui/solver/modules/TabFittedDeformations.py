import numpy as np
from qtpy import QtCore, QtWidgets
from pyvistaqt import QtInteractor
from saenopy.gui.common import QtShortCuts
from saenopy import Result

from saenopy.gui.common.QTimeSlider import QTimeSlider
from .VTK_Toolbar import VTK_Toolbar
from .showVectorField import showVectorField2
from .DeformationDetector import CamPos
from saenopy.gui.common.TabModule import TabModule
from .live_fit import displayed_solver, live_fit_available, fit_status_label


class TabFittedDeformations(TabModule):
    field_description = "The fitted mesh deformations."

    def __init__(self, parent: "BatchEvaluate"):
        super().__init__(parent)

        with self.parent.tabs.createTab("Fitted Deformations") as self.tab:
            with QtShortCuts.QVBoxLayout() as layout:
                self.label_tab = QtWidgets.QLabel(self.field_description).addToLayout()
                self.label_tab.setWordWrap(True)

                with QtShortCuts.QHBoxLayout() as layout:
                    self.plotter = QtInteractor(None, auto_update=False)  # , theme=pv.themes.DocumentTheme())
                    self.tab.parent().plotter = self.plotter
                    self.plotter.set_background("black")
                    layout.addWidget(self.plotter.interactor)

                    self.z_slider = QTimeSlider("z", self.z_slider_value_changed, "set z position",
                                                QtCore.Qt.Vertical).addToLayout()
                    self.z_slider.t_slider.valueChanged.connect(
                        lambda value: parent.shared_properties.change_property("z_slider", value, self))
                    parent.shared_properties.add_property("z_slider", self)

                self.vtk_toolbar = VTK_Toolbar(self.plotter, self.update_display, segmentation_controls=True,
                                               shared_properties=self.parent.shared_properties).addToLayout()

                self.t_slider = QTimeSlider(connected=self.update_display).addToLayout()
                self.tab.parent().t_slider = self.t_slider

    def z_slider_value_changed(self):
        self.update_display()

    def checkTabEnabled(self, result: Result) -> bool:
        return any(self.frame_available(result, frame)
                   for frame in range(len(getattr(result, "solvers", None) or [])))

    def frame_available(self, result, frame):
        if getattr(result, "_live_fit_active", False):
            return live_fit_available(result, frame)
        return getattr(displayed_solver(result, frame), "regularisation_results", None) is not None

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
        super().setResult(result)
        self.update_fit_status()
        if result and result.stacks and result.stacks[0]:
            self.z_slider.setRange(0, result.stacks[0].shape[2] - 1)
            self.z_slider.setValue(self.result.stacks[0].shape[2] // 2)

            if result.stacks[0].channels:
                self.vtk_toolbar.channel_select.setValues(np.arange(len(result.stacks[0].channels)), result.stacks[0].channels)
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
        if M is not None:
            cam_pos = None
            if self.plotter.camera_position is not None and CamPos.cam_pos_initialized is True:
                cam_pos = self.plotter.camera_position
            CamPos.cam_pos_initialized = True
            mesh = M.mesh
            self.plotter.interactor.setToolTip(str(self.result.solve_parameters) + f"\nNodes {mesh.nodes.shape[0]}\nTets {mesh.tetrahedra.shape[0]}")
            showVectorField2(self, mesh, "displacements")
            #showVectorField(self.plotter, M, M.U, "displacements", factor=0.1, scalebar_max=self.vtk_toolbar.getScaleMax(), show_nan=self.vtk_toolbar.use_nans.value())
            if cam_pos is not None:
                self.plotter.camera_position = cam_pos
        else:
            self.vtk_toolbar.segmentation_view(None)
            self.plotter.interactor.setToolTip("")
            self.plotter.clear()
            self.plotter.render()
