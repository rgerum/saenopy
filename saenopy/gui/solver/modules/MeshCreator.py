import os
from qtpy import QtCore, QtWidgets, QtGui
import numpy as np
import qtawesome as qta
from typing import Tuple
from pathlib import Path

import saenopy
import saenopy.multigrid_helper
import saenopy.get_deformations
import saenopy.materials
from saenopy import Result
from saenopy.gui.common import QtShortCuts
from saenopy.gui.common.gui_classes import CheckAbleGroup


from saenopy.gui.common.PipelineModule import PipelineModule, StateEnum
from saenopy.gui.common.code_export import get_code, export_as_string
from saenopy.image_sources import get_custom_mask
from saenopy.mesh_boundaries import FIXED_FACES, interpolation_mesh_bounds
from .image_source_dialog import ImageSourceChoice, ImageSourceDialog, source_choices


class MeshSizeWidget(QtWidgets.QWidget):
    valueChanged = QtCore.Signal(object)

    def __init__(self):
        super().__init__()
        with QtShortCuts.QVBoxLayout(self):
            with QtShortCuts.QHBoxLayout():
                self.input_mesh_size_same = QtShortCuts.QInputBool(None, "mesh size same as stack", True,
                                                                   #value_changed=self.valueChanged,
                                                                   tooltip="make the mesh size the same as the piv mesh")
            with QtShortCuts.QHBoxLayout():
                self.input_mesh_size_x = QtShortCuts.QInputNumber(None, "x", 200, step=1, unit="μm",
                                                                  tooltip="the custom new mesh size")
                self.input_mesh_size_y = QtShortCuts.QInputNumber(None, "y", 200, step=1, unit="μm",
                                                                  tooltip="the custom new mesh size")
                self.input_mesh_size_z = QtShortCuts.QInputNumber(None, "z", 200, step=1, unit="μm",
                                                                  tooltip="the custom new mesh size")
            self.input_mesh_size_x.valueChanged.connect(self.valueChangedCallback)
            self.input_mesh_size_y.valueChanged.connect(self.valueChangedCallback)
            self.input_mesh_size_z.valueChanged.connect(self.valueChangedCallback)
            self.input_mesh_size_same.valueChanged.connect(self.valueChangedCallback)

            self.setValue("piv")

    def valueChangedCallback(self):
        self.input_mesh_size_x.setDisabled(self.input_mesh_size_same.value())
        self.input_mesh_size_y.setDisabled(self.input_mesh_size_same.value())
        self.input_mesh_size_z.setDisabled(self.input_mesh_size_same.value())
        self.valueChanged.emit(self.value())

    def value(self):
        if self.input_mesh_size_same.value():
            return "piv"
        else:
            return (self.input_mesh_size_x.value(), self.input_mesh_size_y.value(), self.input_mesh_size_z.value())

    def setValue(self, value):
        if value == "piv":
            self.input_mesh_size_same.setValue(True)
        else:
            self.input_mesh_size_same.setValue(False)
            self.input_mesh_size_x.setValue(value[0])
            self.input_mesh_size_y.setValue(value[1])
            self.input_mesh_size_z.setValue(value[2])
        self.input_mesh_size_x.setDisabled(self.input_mesh_size_same.value())
        self.input_mesh_size_y.setDisabled(self.input_mesh_size_same.value())
        self.input_mesh_size_z.setDisabled(self.input_mesh_size_same.value())

class CancelSignal:
    cancel = False


FIXED_FACE_LABELS = {
    face: face[0].upper() + ("−" if end == 0 else "+")
    for face, (_, end) in FIXED_FACES.items()
}


class FixedBoundariesDialog(QtWidgets.QDialog):
    preview_changed = QtCore.Signal()

    def __init__(self, parent, selected_faces):
        super().__init__(parent)
        self.setWindowTitle("Fixed boundaries")
        layout = QtWidgets.QVBoxLayout(self)
        label = QtWidgets.QLabel("Checked faces are held at zero displacement.")
        layout.addWidget(label)
        faces_layout = QtWidgets.QGridLayout()
        layout.addLayout(faces_layout)
        self.faces = {}
        for index, (face, label) in enumerate(FIXED_FACE_LABELS.items()):
            checkbox = QtWidgets.QCheckBox(label)
            checkbox.setChecked(face in selected_faces)
            checkbox.toggled.connect(self.preview_changed)
            faces_layout.addWidget(checkbox, *divmod(index, 2))
            self.faces[face] = checkbox

        layout.addWidget(QtWidgets.QLabel("Applies the next time you interpolate the mesh."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                            QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_faces(self):
        return [face for face, checkbox in self.faces.items() if checkbox.isChecked()]


class MeshCreator(PipelineModule):
    mesh_size = [200, 200, 200]
    pipeline_name = "interpolate mesh"

    pipeline_allow_cancel = True
    pipeline_button_name = "interpolate mesh"

    def __init__(self, parent: "BatchEvaluate", layout):
        super().__init__(parent, layout)
        self._boundaries_dialog = None

        with QtShortCuts.QVBoxLayout(self) as layout:
            layout.setContentsMargins(0, 0, 0, 0)
            with CheckAbleGroup(self, "interpolate mesh", url="https://saenopy.readthedocs.io/en/latest/interface_solver.html#create-finite-element-mesh").addToLayout() as self.group:

                with QtShortCuts.QVBoxLayout():

                    with QtShortCuts.QHBoxLayout() as layout2:
                        self.input_reference = QtShortCuts.QInputChoice(None, "reference stack", "next",
                                                                        ["next", "median"], tooltip="the reference for the deformations")
                        self.input_reference.setEnabled(False)
                        self.input_element_size = QtShortCuts.QInputNumber(None, "mesh elem. size", 7, unit="μm", tooltip="the element size of the regularisatio mesh")
                        layout2.addStretch()

                    self.input_mesh_size = MeshSizeWidget().addToLayout()

                    with QtShortCuts.QHBoxLayout():
                        self.input_outlier_filter = QtShortCuts.QInputBool(
                            None, "remove deformation outliers", True,
                            tooltip="Check x, y and z separately on the PIV grid before interpolation. "
                                    "If any component is an outlier, exclude the whole vector. "
                                    "Interpolation retains the usual nearest fallback where linear "
                                    "interpolation is missing; an invalid nearest vector stays NaN.")
                        self.input_outlier_thresh = QtShortCuts.QInputNumber(
                            None, "outlier thresh.", 4.0, step=0.5, float=True,
                            tooltip="For each PIV component, compare its signed value with the median "
                                    "in a centered 5x5x5 node window (up to 124 neighbours, excluding itself). "
                                    "At edges use only existing nodes; omit invalid vectors. "
                                    "Use all available valid neighbours, without expanding the window. "
                                    "With no valid neighbours leave the vector unchanged. "
                                    "Reject the whole vector if any component deviation exceeds both "
                                    "threshold * (local median absolute deviation + noise regularisation) "
                                    "and the local amplitude floor. Absolute terms default to 0.3 µm. "
                                    "Smaller thresholds reject more vectors; this is not a z-score.")
                        self.input_outlier_filter.valueChanged.connect(
                            lambda: self.input_outlier_thresh.setDisabled(not self.input_outlier_filter.value()))

                    self.custom_mask_toggle = QtShortCuts.QInputBool(
                        None, "use 2D exclusion mask", False, stretch=True,
                        tooltip="Optionally ignore target deformations using a 2D image mask.")
                    self.input_use_custom_mask = self.custom_mask_toggle.checkbox
                    self.input_custom_mask = ImageSourceChoice(
                        None, "mask image", None,
                        [None, ImageSourceChoice.ADD], ["none", "Add custom mask…"],
                        tooltip="Nonzero pixels of a 2D mask exclude target deformations through all Z. "
                                "Reset and re-interpolate the mesh to apply a changed selection.")
                    self.input_custom_mask.add_requested.connect(self.add_custom_mask)
                    self.input_use_custom_mask.toggled.connect(self._toggle_custom_mask)
                    self.input_custom_mask.hide()

                    with QtShortCuts.QHBoxLayout() as boundary_row:
                        self.boundaries_button = QtWidgets.QPushButton("Fixed boundaries…").addToLayout()
                        self.boundaries_button.clicked.connect(self._open_boundaries)
                        self.boundaries_status = QtWidgets.QLabel("Off")
                        self.boundaries_status.setWordWrap(True)
                        boundary_row.addWidget(self.boundaries_status, 1)

                    with QtShortCuts.QHBoxLayout():
                        self.input_button = QtWidgets.QPushButton("interpolate mesh").addToLayout()
                        self.input_button.clicked.connect(self.start_process)
                        self.input_button_text = QtWidgets.QLabel().addToLayout()
                        self.input_button_text.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

                        self.input_button_reset = QtShortCuts.QPushButton(None, "", self.reset, icon=qta.icon("fa5s.trash-alt"),
                                                                          tooltip="reset")
                        self.input_button_reset.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

        self.setParameterMapping("mesh_parameters", {
            "reference_stack": self.input_reference,
            "element_size": self.input_element_size,
            "mesh_size": self.input_mesh_size,
            "outlier_filter": self.input_outlier_filter,
            "outlier_thresh": self.input_outlier_thresh,
            "custom_mask": self.input_custom_mask,
        })
        self.input_element_size.valueChanged.connect(self._update_boundary_preview)
        self.input_mesh_size.valueChanged.connect(self._update_boundary_preview)
        self.parent.tab2.t_slider.t_slider.valueChanged.connect(self._update_boundary_preview)
        self.parent.tasks_changed.connect(self._update_mask_controls)
        self.parent.tasks_changed.connect(self._update_boundary_controls)
        self._update_mask_controls()
        self._update_boundary_controls()

    def _open_boundaries(self):
        if self._boundaries_dialog is not None:
            self._boundaries_dialog.raise_()
            return
        faces = self.result.mesh_parameters_tmp.get("fixed_boundaries") or ()
        dialog = self._boundaries_dialog = FixedBoundariesDialog(self, faces)
        dialog.preview_changed.connect(self._update_boundary_preview)
        dialog.finished.connect(self._close_boundaries)
        self.parent.tabs.setCurrentWidget(self.parent.tab2.tab.parent())
        self._update_boundary_preview()
        dialog.show()

    def _close_boundaries(self, status):
        dialog = self._boundaries_dialog
        self._boundaries_dialog = None
        if status == QtWidgets.QDialog.Accepted:
            self.result.mesh_parameters_tmp["fixed_boundaries"] = dialog.selected_faces()
        dialog.deleteLater()
        self._update_boundary_preview()

    def _update_boundary_status(self, selected, applied):
        def summarize(faces):
            return ", ".join(label for face, label in FIXED_FACE_LABELS.items() if face in faces) or "Off"

        selection = summarize(selected)
        if applied is None:
            status = f"{selection} (next mesh)" if selected else selection
        elif set(applied) != set(selected):
            status = f"{summarize(applied)} (applied) / {selection} (next mesh)"
        else:
            status = f"{selection} (applied)" if selected else selection
        self.boundaries_status.setText(status)

    def _update_boundary_preview(self, *_):
        preview = self.parent.tab2
        if preview.result is not self.result:
            return
        dialog = self._boundaries_dialog
        if not self.check_available(self.result):
            self.boundaries_status.setText("Off")
            preview.set_fixed_boundary_preview(None, ())
            return

        frame = preview.t_slider.value()
        nodes = self.result.mesh_piv[frame].nodes
        params = self.result.mesh_parameters_tmp
        solvers = self.result.solvers or []
        solver = solvers[frame] if frame < len(solvers) else None
        selected = params.get("fixed_boundaries") or ()
        saved = self.result.mesh_parameters or {}
        applied = (saved.get("fixed_boundaries") or ()) if solver is not None else None
        self._update_boundary_status(selected, applied)
        if dialog is not None:
            faces = dialog.selected_faces()
        elif solver is not None:
            faces = applied
        else:
            faces = selected
        if not faces:
            preview.set_fixed_boundary_preview(None, ())
            return

        if dialog is None and solver is not None:
            mesh_nodes = solver.mesh.nodes
            bounds = np.stack((mesh_nodes.min(axis=0), mesh_nodes.max(axis=0)), axis=1)
        else:
            try:
                bounds = interpolation_mesh_bounds(nodes, params)
            except ValueError:
                preview.set_fixed_boundary_preview(None, ())
                return
        centre = (nodes.max(axis=0) + nodes.min(axis=0)) / 2
        preview.set_fixed_boundary_preview((bounds + centre[:, None]) * 1e6, faces)

    def _update_boundary_controls(self):
        available = self.check_available(self.result) and not self.parent.has_scheduled_tasks()
        self.boundaries_button.setEnabled(available)
        if not available and self._boundaries_dialog is not None:
            self._boundaries_dialog.reject()

    def _mask_blocked(self):
        return (self.result is None or not self.result.stacks or self.parent.has_scheduled_tasks()
                or self.get_result_state(self.result) in
                (StateEnum.scheduled, StateEnum.running, StateEnum.cancelling))

    def _update_mask_controls(self):
        available = not self._mask_blocked()
        self.custom_mask_toggle.setEnabled(available)
        self.input_custom_mask.setEnabled(available and self.input_use_custom_mask.isChecked())

    def _toggle_custom_mask(self, enabled):
        self.input_custom_mask.setVisible(enabled)
        if not enabled:
            self.input_custom_mask.setValue(None, send_signal=True)
        self._update_mask_controls()

    def state_changed(self, result):
        super().state_changed(result)
        self._update_mask_controls()
        self._update_boundary_controls()
        if result is self.result:
            self._update_boundary_preview()

    def _populate_masks(self, result):
        choices = source_choices(result, "mask")
        self.input_custom_mask.setValues(
            [None] + [key for key, _ in choices] + [ImageSourceChoice.ADD],
            ["none"] + [name for _, name in choices] + ["Add custom mask…"])
        self.input_custom_mask.setValue(None)

    def add_custom_mask(self):
        if self._mask_blocked():
            return
        dialog = ImageSourceDialog(self, self.result, "mask")
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            self._populate_masks(self.result)
            self.input_use_custom_mask.setChecked(True)
            self.input_custom_mask.setValue(dialog.source_key, send_signal=True)
            self.result.save()

    def cancel_process(self):
        self.set_result_state(self.result, StateEnum.cancelling)
        self.parent.result_changed.emit(self.result)

        self.cancel_p.cancel = True

    def reset(self):
        if self.result is not None:
            if self.parent.has_scheduled_tasks():
                raise ValueError("Tasks are still scheduled")
            self.result.reset_solver()
            self.set_result_state(self.result, StateEnum.idle)
            self.parent.result_changed.emit(self.result)

    def check_available(self, result: Result):
        valid = result is not None and result.mesh_piv is not None and len(result.mesh_piv) and result.mesh_piv[0] is not None
        if not valid:
            return False
        for piv in result.mesh_piv:
            if piv is None:
                return False
        return True

    def check_status(self, result: Result) -> Tuple[str, int, int]:
        if result is None or result.solvers is None:
            return "not-available", 0, 0
        max_count = len(result.solvers)
        count = 0
        for solver in result.solvers:
            if solver is None:
                break
            count += 1
        if count < max_count:
            return "progress", count, max_count
        return "finished", max_count, max_count

    @staticmethod
    def _prepare_gui_parameters(result):
        saved = result.mesh_parameters or {}
        if getattr(result, "mesh_parameters_tmp", None) is None:
            result.mesh_parameters_tmp = dict(saved)
        # Missing GUI options must not inherit another measurement's widgets.
        for key, default in (("outlier_filter", True), ("outlier_thresh", 4.0), ("custom_mask", None)):
            result.mesh_parameters_tmp.setdefault(key, saved.get(key, default))

    def start_process(self, x=None, result=None):
        target = result if result is not None else self.result
        if target is not None:
            self._prepare_gui_parameters(target)
        return super().start_process(x, result)

    def setResult(self, result: Result):
        if self._boundaries_dialog is not None:
            self._boundaries_dialog.reject()
        self._populate_masks(result)
        if result is not None:
            self._prepare_gui_parameters(result)
        super().setResult(result)
        self.input_use_custom_mask.setChecked(self.input_custom_mask.value() is not None)
        if result and result.stacks and result.stacks[0] and result.mesh_parameters:
            if result.stack_reference is None:
                self.input_reference.setValues(["next", "median", "cumul."])
                self.input_reference.setValue(result.mesh_parameters["reference_stack"])
                self.input_reference.setEnabled(True)
            else:
                self.input_reference.setValues(["reference stack"])
                self.input_reference.setEnabled(False)
        self._update_mask_controls()
        self._update_boundary_controls()
        self._update_boundary_preview()

    def update_display(self):
        if self.current_tab_selected is False:
            self.current_result_plotted = False
            return

        if self.result is not None and len(self.result.mesh_piv) > 2:
            self.input_reference.setEnabled(True)
        else:
            self.input_reference.setEnabled(False)

    def process(self, result: Result, mesh_parameters: dict):
        # demo run
        if os.environ.get("DEMO") == "true":  # pragma: no cover
            result.solvers = result.solver_demo
            return
        
        # make sure the solver list exists and has the required length
        if result.solvers is None or len(result.solvers) != len(result.mesh_piv):
            result.solvers = [None] * len(result.mesh_piv)
        
        # correct for the reference state
        displacement_list = saenopy.subtract_reference_state(result.mesh_piv, mesh_parameters["reference_stack"])
        
        # set the parameters
        result.mesh_parameters = mesh_parameters
        self.cancel_p = CancelSignal()
        # iterate over all stack pairs
        for i in range(len(result.mesh_piv)):
            self.parent.signal_process_status_update.emit(f"{i}/{len(result.mesh_piv)} creating mesh", f"{Path(result.output).name}")
            # and create the interpolated solver mesh
            result.solvers[i] = saenopy.interpolate_mesh(
                result.mesh_piv[i], displacement_list[i], mesh_parameters,
                ignore_mask_2d=get_custom_mask(result, i, mesh_parameters))
            if self.cancel_p.cancel is True:
                return "Terminated"
            self.parent.result_changed.emit(result)
        self.parent.signal_process_status_update.emit(f"{i + 1}/{len(result.mesh_piv)} creating mesh",
                                                      f"{Path(result.output).name}")

        # save the meshes
        #print("save")
        #result.save()
        #print("save done")

    def get_code(self) -> Tuple[str, str]:
        MeshCreator._prepare_gui_parameters(self.result)
        import_code = ""
        results = None
        @export_as_string
        def code(my_mesh_params):  # pragma: no cover
            from saenopy.image_sources import get_custom_mask
            # define the parameters to generate the solver mesh and interpolate the piv mesh onto it
            mesh_parameters = my_mesh_params

            # iterate over all the results objects
            for result in results:
                # correct for the reference state
                displacement_list = saenopy.subtract_reference_state(result.mesh_piv, mesh_parameters["reference_stack"])
                # set the parameters
                result.mesh_parameters = mesh_parameters
                # Allocate solver slots and discard fits on the previous mesh.
                result.reset_solver()
                # iterate over all stack pairs
                for i in range(len(result.mesh_piv)):
                    # and create the interpolated solver mesh
                    result.solvers[i] = saenopy.interpolate_mesh(
                        result.mesh_piv[i], displacement_list[i], mesh_parameters,
                        ignore_mask_2d=get_custom_mask(result, i, mesh_parameters))
                # save the meshes
                result.save()
        data = {
            "my_mesh_params": self.result.mesh_parameters_tmp,
        }

        code = get_code(code, data)
        return import_code, code
