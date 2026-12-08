def test_analysis_plot_follows_window_palette():
    from matplotlib.colors import to_rgba
    from qtpy import QtGui, QtWidgets

    from saenopy.gui.solver.analyze.PlottingWindow import PlottingWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = PlottingWindow()
    canvas = window.canvas
    try:
        for background, foreground in (("#202124", "#eeeeee"), ("#f0f0f0", "#171717")):
            palette = window.palette()
            palette.setColor(QtGui.QPalette.Window, QtGui.QColor(background))
            palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(foreground))
            window.setPalette(palette)
            axes = canvas.axes
            axes.clear()
            axes.plot([0, 1], [1e-8, 2e-8], label="NK cell")
            axes.set(xlabel="Time (min)", ylabel="Contractility (nN)")
            axes.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            axes.legend()
            marker = axes.axvline(.5, color="k", gid="analysis-comparison-time")
            bars = axes.bar([0], [1e-8], yerr=[.5e-8], capsize=5, color="tab:orange")
            canvas.draw()

            assert canvas.figure.get_facecolor() == to_rgba(background)
            assert axes.get_facecolor() == to_rgba(background)
            for label in (axes.xaxis.label, axes.yaxis.label, axes.yaxis.get_offset_text(),
                          *axes.get_yticklabels(), *axes.legend_.get_texts()):
                assert to_rgba(label.get_color()) == to_rgba(foreground)
            assert to_rgba(marker.get_color()) == to_rgba(foreground)
            assert bars.patches[0].get_facecolor() == to_rgba("tab:orange")
            _, caps, lines = bars.errorbar.lines
            assert all(to_rgba(cap.get_color()) == to_rgba(foreground) for cap in caps)
            assert all(to_rgba(cap.get_markeredgecolor()) == to_rgba(foreground) for cap in caps)
            assert all(tuple(collection.get_colors()[0]) == to_rgba(foreground) for collection in lines)
        app.processEvents()
    finally:
        window.close()


def test_analysis_plot_redraws_when_window_palette_changes():
    from matplotlib.colors import to_rgba
    from qtpy import QtGui, QtWidgets

    from saenopy.gui.solver.analyze.PlottingWindow import PlottingWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = PlottingWindow()
    canvas = window.canvas
    try:
        window.show()
        canvas.axes.set_ylabel("Surface traction (Pa)")
        canvas.draw()
        app.processEvents()
        for background, foreground in (("#202124", "#eeeeee"), ("#f0f0f0", "#171717")):
            palette = window.palette()
            palette.setColor(QtGui.QPalette.Window, QtGui.QColor(background))
            palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(foreground))
            window.setPalette(palette)
            app.processEvents()
            assert canvas.figure.get_facecolor() == to_rgba(background)
            assert to_rgba(canvas.axes.yaxis.label.get_color()) == to_rgba(foreground)
    finally:
        window.close()
