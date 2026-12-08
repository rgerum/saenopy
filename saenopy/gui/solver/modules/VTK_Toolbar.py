import os
import numpy as np
import qtawesome as qta
from qtpy import QtWidgets
import pyvista as pv
from pyvistaqt.plotting import BasePlotter
from saenopy.gui.common import QtShortCuts
from saenopy.gui.common.resources import resource_icon


class SetValuePseudoWidget:
    def __init__(self, value=None):
        self._value = value

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value


class NullSharedProperties:
    def change_property(self, *args):
        pass

    def add_property(self, *args):
        pass


theme_values = [pv.themes.Theme(), pv.themes.ParaViewTheme(), pv.themes.DarkTheme(), pv.themes.DocumentTheme()]
vtk_toolbars = []
class VTK_Toolbar(QtWidgets.QWidget):
    theme_values = theme_values

    def __init__(self, plotter: BasePlotter, update_display, scalbar_type="deformation", center=False, z_slider=None, channels=None, shared_properties=None, traction_controls=False, segmentation_controls=False):
        super().__init__()
        if shared_properties is None:
            shared_properties = NullSharedProperties()
        self.plotter = plotter
        self.update_display = update_display
        self.z_slider = z_slider
        vtk_toolbars.append(self)

        self.is_force_plot = center
        has_segmentation_controls = segmentation_controls or traction_controls

        with QtShortCuts.QHBoxLayout(self) as layout0:
            layout0.setContentsMargins(0, 0, 0, 0)
            self.theme = QtShortCuts.QInputChoice(None, "Theme", value=self.theme_values[2],
                                                  values=self.theme_values,
                                                  value_names=["default", "paraview", "dark", "document"],
                                                  tooltip="Set a color theme for the 3D view.")
            self.plotter.theme = self.theme_values[2]
            self.plotter.set_background("black")

            auto_scale_icons = [
                resource_icon("autoscale0.ico"),
                resource_icon("autoscale1.ico"),
            ]
            self.auto_scale = QtShortCuts.QInputBool(None, "", icon=auto_scale_icons,
                                                     tooltip="Automatically choose the maximum for the color scale.")
            #self.auto_scale = QtShortCuts.QInputBool(None, "auto color", True, tooltip="Automatically choose the maximum for the color scale.")
            self.auto_scale.setValue(True)
            self.scale_max = QtShortCuts.QInputString(
                None, "", "" if traction_controls else (1000 if self.is_force_plot else 10), type=float,
                none_value=None if self.is_force_plot else "None",
                tooltip="Set the maximum of the color scale.")
            self.auto_scale.valueChanged.connect(
                self.force_auto_scale_changed if traction_controls else self.scale_max_changed)
            self.scale_max.valueChanged.connect(self.scale_max_changed)
            self.scale_max.setDisabled(self.auto_scale.value())
            if self.is_force_plot is True:
                self.auto_scale.valueChanged.connect(
                    lambda value: shared_properties.change_property("auto_scale_force", value, self))
                shared_properties.add_property("auto_scale_force", self)
                self.scale_max.valueChanged.connect(lambda value: shared_properties.change_property("scale_max_force", value, self))
                shared_properties.add_property("scale_max_force", self)
            else:
                self.auto_scale.valueChanged.connect(
                    lambda value: shared_properties.change_property("auto_scale", value, self))
                shared_properties.add_property("auto_scale", self)
                self.scale_max.valueChanged.connect(
                    lambda value: shared_properties.change_property("scale_max", value, self))
                shared_properties.add_property("scale_max", self)

            if traction_controls:
                self.traction_auto_scale = QtShortCuts.QInputBool(
                    None, "", True, icon=auto_scale_icons,
                    tooltip="Use the 99th percentile of absolute values for the active traction component.")
                self.traction_scale_max = QtShortCuts.QInputString(
                    None, "", 10, type=float, unit="Pa", none_value=None,
                    tooltip="Set the maximum of the traction color scale. Leave empty to scale automatically.")
                self.traction_auto_scale.valueChanged.connect(self.traction_auto_scale_changed)
                self.traction_scale_max.valueChanged.connect(self.update_display)
                self.traction_auto_scale.hide()
                self.traction_scale_max.hide()

            self.window_scale = QtWidgets.QWidget()
            self.window_scale.setWindowTitle(
                "Saenopy - Display Settings" if has_segmentation_controls else "Saenopy - Arrow Scale")
            with QtShortCuts.QVBoxLayout(self.window_scale):
                self.arrow_scale = QtShortCuts.QInputNumber(None, "arrow scale", 1, 0.01, 40, use_slider=True, log_slider=True)  ## Extend Slider Max here
                if self.arrow_scale.value() is None:
                    self.arrow_scale.setValue(1)
                self.arrow_scale.valueChanged.connect(self.update_display)
                addition = ""
                if self.is_force_plot:
                    addition = "_force"
                self.arrow_scale.valueChanged.connect(
                    lambda value: shared_properties.change_property("arrow_scale"+addition, value, self))
                shared_properties.add_property("arrow_scale"+addition, self)

                QtWidgets.QLabel("Colormap for arrows").addToLayout()
                self.colormap_chooser = QtShortCuts.QDragableColor("turbo").addToLayout()
                self.colormap_chooser.valueChanged.connect(self.update_display)

                self.colormap_chooser.valueChanged.connect(
                    lambda value: shared_properties.change_property("colormap_chooser"+addition, value, self))

                QtWidgets.QLabel("Colormap for image").addToLayout()
                self.colormap_chooser2 = QtShortCuts.QDragableColor("gray").addToLayout()
                self.colormap_chooser2.valueChanged.connect(self.update_display)

                self.colormap_chooser2.valueChanged.connect(
                    lambda value: shared_properties.change_property("colormap_chooser2" + addition, value, self))
                shared_properties.add_property("colormap_chooser2"+addition, self)
                if has_segmentation_controls:
                    self.surface_opacity = QtShortCuts.QInputNumber(
                        None, "Surface opacity", 14 if self.is_force_plot else 24,
                        0, 100, use_slider=True, float=False, unit="%",
                        tooltip="Set the opacity of the uncolored segmentation surface.")
                    self.surface_color = QtShortCuts.QInputColor(
                        None, "Surface color", "#d3d3d3",
                        tooltip="Choose the color of the uncolored segmentation surface.")
                    for control in (self.surface_opacity, self.surface_color):
                        control.valueChanged.connect(self.update_display)
                        control.hide()
            self.button_arrow_scale = QtShortCuts.QPushButton(None, "", lambda x: self.window_scale.show())
            self.button_arrow_scale.setIcon(resource_icon("arrowscale.ico"))
            if has_segmentation_controls:
                self.button_arrow_scale.setToolTip("Adjust arrows and segmentation display.")

            self.use_nans = QtShortCuts.QInputBool(None, "", icon=[
                resource_icon("nan0.ico"),
                resource_icon("nan1.ico"),
            ], group=False, tooltip="Display nodes which do not have values associated as gray dots.")

            if has_segmentation_controls:
                self.use_surface = QtShortCuts.QInputBool(None, "", 0, icon=["Seg."] * 3)
                button = self.use_surface.button
                button.clicked.connect(self.update_display)
                button.setFixedWidth(button.fontMetrics().horizontalAdvance(button.text()) + 16)
                self.use_surface.hide()
            else:
                self.use_surface = QtShortCuts.QInputBool(
                    None, "seg.", value=False, group=False,
                    tooltip="Display the segmented cell-surface nodes (on which the surface "
                            "regularization allows traction) as cyan spheres. Preview also shows "
                            "the measured voxel surface transparently; gaps between the spheres "
                            "alone do not mean the segmentation is open. No artificial caps are added.")
                self.use_surface.valueChanged.connect(self.update_display)

            if self.is_force_plot:
                tooltip = ("Use logarithmic scaling for force arrows or traction colors." if traction_controls
                           else "Display arrow length and color in logarithmic scale.")
                self.use_log = QtShortCuts.QInputBool(None, "log", value=True, tooltip=tooltip)
                self.use_log.valueChanged.connect(self.update_display)

            if traction_controls:
                self.use_tractions = QtShortCuts.QInputBool(None, "", 0, icon=["Forces"] + ["Tractions"] * 3)
                self.use_tractions.button.setToolTip(
                    "Cycle through traction magnitude, signed normal, tangential magnitude, and force arrows.")
                button = self.use_tractions.button
                button.setFixedWidth(button.fontMetrics().horizontalAdvance("Tractions") + 16)
                self.use_tractions.hide()

            self.use_nans.valueChanged.connect(self.update_display)
            self.show_grid = QtShortCuts.QInputBool(None, "", True,
                                                     tooltip="Display a grid or a bounding box.", icon=[
                    resource_icon("grid.ico"),
                    resource_icon("grid2.ico"),
                    resource_icon("grid3.ico"),
                    resource_icon("grid3.ico"),
                ])
            self.show_grid.valueChanged.connect(self.update_display)
            self.show_grid.valueChanged.connect(lambda value: shared_properties.change_property("show_grid", value, self))
            shared_properties.add_property("show_grid", self)


            if center is True:
                self.use_center = QtShortCuts.QInputBool(None, "", icon=[
                    resource_icon("center0.ico"),
                    resource_icon("center1_F.ico"),
                    resource_icon("center1_D.ico"),
                ], group=False, tooltip=[
                    "Hide the center of the force or deformation field.",
                    "Display the center of the force field.",
                    "Display the center of the deformation field.",
                ])
                self.use_center.valueChanged.connect(self.update_display)

            layout0.addStretch()

            self.show_image = QtShortCuts.QInputBool(None, "", True,
                                                   tooltip="Display the stack image in the stack or at the bottom.", icon=[
                    resource_icon("show_image3.ico"),
                    resource_icon("show_image.ico"),
                    resource_icon("show_image2.ico"),
                ])
            self.show_image.valueChanged.connect(self.update_display)
            self.show_image.valueChanged.connect(
                lambda value: shared_properties.change_property("show_image", value, self))
            shared_properties.add_property("show_image", self)

            self.channel_select = QtShortCuts.QInputChoice(None, "", 0, [0], ["       "], tooltip="From which channel to display the stack image.")
            self.channel_select.valueChanged.connect(self.update_display)
            self.channel_select.valueChanged.connect(
                lambda value: shared_properties.change_property("channel_select", value, self))
            shared_properties.add_property("channel_select", self)

            self.button_z_proj = QtShortCuts.QInputBool(None, "", icon=[
                resource_icon("slice0.ico"),
                resource_icon("slice1.ico"),
                resource_icon("slice2.ico"),
                resource_icon("slice_all.ico"),
            ], group=False, tooltip=["Show only the current z slice",
                                     "Show a maximum intensity projection over +-5 z slices",
                                     "Show a maximum intensity projection over +-10 z slices",
                                     "Show a maximum intensity projection over all z slices"])
            self.button_z_proj.valueChanged.connect(self.update_display)
            #self.button_z_proj.valueChanged.connect(lambda value: self.setZProj([0, 5, 10, 1000][value]))
            self.button_z_proj.valueChanged.connect(
                lambda value: shared_properties.change_property("button_z_proj", value, self))
            shared_properties.add_property("button_z_proj", self)

            self.contrast_enhance = QtShortCuts.QInputBool(None, "", icon=[
                resource_icon("contrast0.ico"),
                resource_icon("contrast1.ico"),
            ], group=False, tooltip="Toggle contrast enhancement")
            self.contrast_enhance.valueChanged.connect(self.update_display)
            self.contrast_enhance.valueChanged.connect(
                lambda value: shared_properties.change_property("contrast_enhance", value, self))
            self.contrast_enhance.valueChanged.connect(lambda x: self.contrast_enhance_values.setValue(None))
            self.contrast_enhance_values = SetValuePseudoWidget()
            shared_properties.add_property("contrast_enhance", self)

            QtShortCuts.QVLine()

            self.theme.valueChanged.connect(lambda x: self.new_plotter(x))

            self.button = QtWidgets.QPushButton(qta.icon("fa5s.home"), "").addToLayout()
            self.button.setToolTip("reset view")
            self.button.clicked.connect(lambda x: self.plotter.isometric_view())

            def save():
                new_path = QtWidgets.QFileDialog.getSaveFileName(None, "Save Images", os.getcwd())[0]
                # if we got one, set it
                if new_path:
                    print(new_path)
                    self.plotter.screenshot(new_path)

            #self.button2 = QtWidgets.QPushButton(qta.icon("mdi.floppy"), "").addToLayout()
            #self.button2.setToolTip("save")
            #self.button2.clicked.connect(save)

    def property_changed(self, name, value):
        if name == "show_grid":
            if value != self.show_grid.value():
                self.show_grid.setValue(value)
                self.update_display()
        if name == "show_image":
            if value != self.show_image.value():
                self.show_image.setValue(value)
                self.update_display()
        if name == "channel_select":
            if value != self.channel_select.value():
                if value < len(self.channel_select.value_names):
                    self.channel_select.setValue(value)
                else:
                    self.channel_select.setValue(0)
                self.update_display()
        if name == "button_z_proj":
            if value != self.button_z_proj.value():
                self.button_z_proj.setValue(value)
                self.update_display()
        if name == "contrast_enhance":
            if value != self.contrast_enhance.value():
                self.contrast_enhance.setValue(value)
                self.update_display()

        addition = ""
        if self.is_force_plot:
            addition = "_force"

        if name == "auto_scale"+addition:
            if value != self.auto_scale.value():
                self.auto_scale.setValue(value)
                self.scale_max.setDisabled(self.auto_scale.value())
                self.update_display()
        if name == "scale_max"+addition:
            if value != self.scale_max.value():
                self.scale_max.setValue(value)
                self.update_display()
        if name == "colormap_chooser"+addition:
            if value != self.colormap_chooser.value():
                self.colormap_chooser.setValue(value)
                self.update_display()
        if name == "arrow_scale"+addition:
            if value is None:
                value = 1
            if value != self.arrow_scale.value():
                self.arrow_scale.setValue(value)
                self.update_display()

    def force_auto_scale_changed(self, automatic):
        maximum = getattr(self.plotter, "auto_value", None)
        if (not automatic and self.getScaleMax() is None
                and maximum is not None and np.isfinite(maximum) and maximum > 0):
            if self.use_log.value():
                maximum = 10.**maximum
            self.scale_max.setValue(float(f"{maximum:.4g}"), send_signal=True)
            return
        self.scale_max_changed()

    def scale_max_changed(self):
        self.scale_max.setDisabled(self.auto_scale.value())
        if getattr(self.plotter, "auto_value", None) is not None:
            scalebar_max = self.getScaleMax()
            if scalebar_max is None:
                self.plotter.update_scalar_bar_range([0, self.plotter.auto_value])
            else:
                self.plotter.update_scalar_bar_range([0, scalebar_max])
        self.update_display()

    def getScaleMax(self):
        if self.auto_scale.value():
            return None
        try:
            maximum = self.scale_max.value()
        except ValueError:
            return None
        if self.is_force_plot:
            if maximum is None or not np.isfinite(maximum) or maximum <= 0:
                return None
            if self.use_log.value():
                return np.log10(maximum) if maximum > 1 else None
        return maximum

    def segmentation_view(self, mesh):
        preview = getattr(mesh, "_segmentation_preview", None)
        mask = preview[2] if preview is not None else getattr(mesh, "cell_boundary_mask", None)
        has_surface = preview is not None or getattr(mesh, "surface_tractions", None) is not None
        self.surface_opacity.setVisible(has_surface)
        self.surface_color.setVisible(has_surface)
        modes = [0]
        if has_surface:
            modes.append(1)
        if mask is not None and np.any(mask):
            modes.append(2)
        self.use_surface.setVisible(len(modes) > 1)
        if len(modes) == 1:
            return "off"

        mode = self.use_surface.value()
        if mode not in modes:
            mode = next((option for option in modes if option > mode), 0)
            self.use_surface.setValue(mode)
        next_mode = modes[(modes.index(mode) + 1) % len(modes)]
        self.use_surface.button.setToolTip(("Hide segmentation.", "Show the segmented surface.",
                                            "Show the FEM surface nodes.")[next_mode])
        return ("off", "surface", "points")[mode]

    def segmentation_style(self):
        return dict(segmentation_color=self.surface_color.value(),
                    segmentation_opacity=self.surface_opacity.value() / 100)

    def set_traction_scale_visible(self, visible):
        if visible and self.traction_auto_scale.isHidden():
            self.traction_auto_scale.setValue(True)
            self.traction_auto_scale.last_emited_value = True
            self.traction_scale_max.setDisabled(True)
        self.auto_scale.setVisible(not visible)
        self.scale_max.setVisible(not visible)
        self.traction_auto_scale.setVisible(visible)
        self.traction_scale_max.setVisible(visible)

    def traction_auto_scale_changed(self):
        self.traction_scale_max.setDisabled(self.traction_auto_scale.value())
        self.update_display()

    def get_traction_scale_max(self):
        if self.traction_auto_scale.value():
            return None
        try:
            return self.traction_scale_max.value()
        except ValueError:
            # Re-entering the previous valid value must replace the fallback.
            self.traction_scale_max.last_emited_value = None
            return None

    def new_plotter(self, x, no_recursion=False):
        if self.plotter.theme == x:
            return
        if no_recursion is False:
            for widget in vtk_toolbars:
                if widget is not self:
                    widget.theme.setValue(x)
                    widget.new_plotter(x, no_recursion=True)
        self.plotter.theme = x
        self.plotter.set_background(self.plotter._theme.background)
        self.update_display()
