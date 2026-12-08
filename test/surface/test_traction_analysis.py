from types import SimpleNamespace

import numpy as np
import pytest

from saenopy.surface_tractions import summarize_surface_tractions


pytestmark = pytest.mark.usefixtures("isolated_qt_settings")


@pytest.fixture
def traction():
    return {
        "traction_pa": np.array([[4., 0, 0], [0, -10., 0], [0, 0, 0], [np.nan, 0, 0], [1000., 0, 0]]),
        "area_m2": np.array([90., 7., 3., 200., 0.]) * 1e-12,
    }


def test_surface_traction_summary_weights_area_and_excludes_unassigned_faces(traction):
    mean, percentile, integral = summarize_surface_tractions(traction)
    assert (mean, percentile) == pytest.approx((4.3, 10.))
    assert integral * 1e9 == pytest.approx(.43)
    assert np.isnan(summarize_surface_tractions(None)).all()
    assert np.isnan(summarize_surface_tractions({**traction, "area_m2": np.zeros(5)})).all()
    assert summarize_surface_tractions({**traction, "traction_pa": np.zeros((5, 3))}) == (0., 0., 0.)


def test_analysis_offers_traction_metrics_for_surface_series_only(monkeypatch, traction):
    from qtpy import QtWidgets

    from saenopy import Result
    from saenopy.gui.solver.analyze.PlottingWindow import PlottingWindow, TRACTION_METRICS

    def solver(surface):
        return SimpleNamespace(
            regularisation_results=np.ones((2, 3)),
            mesh=SimpleNamespace(surface_tractions=surface, regularisation_mask=np.ones(2, dtype=bool),
                                 strain_energy=1e-9, forces=np.zeros((2, 3)),
                                 displacements_target=np.ones((2, 3))),
            get_center=lambda mode: np.zeros(3),
            get_contractility=lambda center_mode: 1e-9,
            get_polarity=lambda: .5,
        )

    def result(solvers):
        return SimpleNamespace(solvers=solvers, time_delta=60, get_data_structure=lambda: {"time_delta": 60})

    zero = {**traction, "traction_pa": np.zeros_like(traction["traction_pa"])}
    files = {"classic.saenopy": result([solver(None)]),
             "surface.saenopy": result([None, solver(traction), solver(zero)])}
    monkeypatch.setattr(Result, "load", lambda path: files[path])

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = PlottingWindow()
    try:
        window.add_files(["classic.saenopy"])
        assert not TRACTION_METRICS.keys() & set(window.type.values)
        window.add_files(["surface.saenopy"])
        assert all(metric in window.type.values for metric in TRACTION_METRICS)
        window.list2.setCurrentRow(1)
        for choice, expected in zip(TRACTION_METRICS, (4.3, 10., .43)):
            window.type.setValue(choice)
            window.run2()
            axes = window.canvas.axes
            assert axes.get_ylabel() == TRACTION_METRICS[choice][1]
            np.testing.assert_allclose(axes.lines[0].get_ydata(), [np.nan, expected, 0.])
        window.list2.setCurrentRow(0)
        window.run2()
        assert np.isnan(window.canvas.axes.lines[0].get_ydata()).all()
        window.list2.data[1][1] = False
        window.replot()
        assert not TRACTION_METRICS.keys() & set(window.type.values)
        window.list2.data[1][1] = True
        window.replot()
        window.list2.setCurrentRow(1)
        window.type.combobox.setCurrentIndex(window.type.values.index("integrated traction magnitude"))
        assert window.canvas.axes.get_ylabel() == "Integrated traction magnitude (nN)"
        app.processEvents()
    finally:
        window.close()
