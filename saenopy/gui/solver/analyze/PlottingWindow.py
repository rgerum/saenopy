import numpy as np
import pandas as pd

from saenopy import Result
from saenopy.gui.common import QtShortCuts
from saenopy.gui.common.PlottingWindowBase import PlottingWindowBase
from saenopy.surface_tractions import summarize_surface_tractions


BASE_METRICS = (
    "strain_energy", "contractility (force center)", "contractility (deformations center)",
    "contractility (force center t0)", "contractility (deformations center t0)",
    "polarity", "99_percentile_deformation", "99_percentile_force",
)
TRACTION_METRICS = {
    "mean surface traction": ("mean_traction_pa", "Mean surface traction (Pa)"),
    "P95 surface traction": ("p95_traction_pa", "P95 surface traction (Pa)"),
    "integrated traction magnitude": ("integral_traction_magnitude_nN", "Integrated traction magnitude (nN)"),
}


def _deformation_center(solver):
    try:
        return solver.get_center(mode="deformation")
    except np.linalg.LinAlgError:
        # A zero or collinear displacement field has no unique center.
        return None


class PlottingWindow(PlottingWindowBase):
    settings_key = "Seanopy_deformation"
    file_extension = ".saenopy"

    def add_parameters(self):
        self.type = QtShortCuts.QInputChoice(None, "type", "strain_energy", list(BASE_METRICS))
        self.type.valueChanged.connect(self.replot)
        self.agg = QtShortCuts.QInputChoice(None, "aggregate", "mean (± sem)",
                                            ["mean (± sem)", "max", "min", "median (± sem)"])
        self.agg.valueChanged.connect(self.replot)

    def check_results_with_time(self):
        mean_column = TRACTION_METRICS["mean surface traction"][0]
        has_tractions = any(
            mean_column in res.resulting_data and res.resulting_data[mean_column].notna().any()
            for _, group_checked, files, _ in self.data_folders if group_checked
            for _, checked, res, _ in files if checked
        )
        choices = [*BASE_METRICS, *(TRACTION_METRICS if has_tractions else ())]
        if self.type.values != choices:
            selected = self.type.value()
            self.type.setValues(choices)
            self.type.setValue(selected if selected in choices else choices[0])
            self.type.last_emited_value = self.type.value()
        super().check_results_with_time()

    def load_file(self, file):
        res: Result = Result.load(file)
        solvers = res.solvers or []
        if not any(solver is not None and solver.regularisation_results is not None for solver in solvers):
            return
        first_frame = solvers[0]
        center_f_t0 = center_d_t0 = None
        if first_frame is not None and first_frame.regularisation_results is not None:
            center_f_t0 = first_frame.get_center(mode="force")
            center_d_t0 = _deformation_center(first_frame)
        rows = []
        for i, M in enumerate(solvers):
            row = {"t": i * (res.time_delta or 0), "filename": file}
            rows.append(row)
            if M is None or M.regularisation_results is None:
                continue
            center_d = _deformation_center(M)
            mean, p95, integral = summarize_surface_tractions(M.mesh.surface_tractions)
            row.update({
                "strain_energy_J": M.mesh.strain_energy,
                "contractility_nN (force center)": M.get_contractility(center_mode="force")*1e9,
                "contractility_nN (deformations center)": (
                    M.get_contractility(center_mode=center_d)*1e9 if center_d is not None else np.nan),
                "contractility_nN (force center t0)": (
                    M.get_contractility(center_mode=center_f_t0)*1e9 if center_f_t0 is not None else np.nan),
                "contractility_nN (deformations center t0)": (
                    M.get_contractility(center_mode=center_d_t0)*1e9 if center_d_t0 is not None else np.nan),
                "polarity": M.get_polarity(),
                "99_percentile_deformation_µm": np.nanpercentile(
                    np.linalg.norm(M.mesh.displacements_target[M.mesh.regularisation_mask], axis=1), 99)*1e6,
                "99_percentile_force_nN": np.nanpercentile(
                    np.linalg.norm(M.mesh.forces[M.mesh.regularisation_mask], axis=1), 99)*1e9,
                "mean_traction_pa": mean,
                "p95_traction_pa": p95,
                "integral_traction_magnitude_nN": integral * 1e9,
            })
        res.resulting_data = pd.DataFrame(rows)
        return res
               
        
    def get_label(self):
        if self.type.value() in TRACTION_METRICS:
            return TRACTION_METRICS[self.type.value()]
        if self.type.value() == "strain_energy":
            mu_name = 'strain_energy_J'
            y_label = 'Strain Energy (J)'
        elif self.type.value() == "contractility (force center)":
            mu_name = 'contractility_nN (force center)'
            y_label = 'Contractility (nN)'
        elif self.type.value() == "contractility (deformations center)":
            mu_name = 'contractility_nN (deformations center)'
            y_label = 'Contractility (nN)'
        elif self.type.value() == "contractility (force center t0)":
            mu_name = 'contractility_nN (force center t0)'
            y_label = 'Contractility (nN)'
        elif self.type.value() == "contractility (deformations center t0)":
            mu_name = 'contractility_nN (deformations center t0)'
            y_label = 'Contractility (nN)'
        elif self.type.value() == "polarity":
            mu_name = 'polarity'
            y_label = 'Polarity'
        elif self.type.value() == "99_percentile_deformation":
            mu_name = '99_percentile_deformation_µm'
            y_label = 'Deformation (µm)'
        elif self.type.value() == "99_percentile_force":
            mu_name = '99_percentile_force_nN'
            y_label = 'Force (nN)'
        return mu_name, y_label
