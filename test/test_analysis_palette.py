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
            canvas.draw()

            assert canvas.figure.get_facecolor() == to_rgba(background)
            assert axes.get_facecolor() == to_rgba(background)
            for label in (axes.xaxis.label, axes.yaxis.label, axes.yaxis.get_offset_text(),
                          *axes.get_yticklabels(), *axes.legend_.get_texts()):
                assert to_rgba(label.get_color()) == to_rgba(foreground)
        app.processEvents()
    finally:
        window.close()
