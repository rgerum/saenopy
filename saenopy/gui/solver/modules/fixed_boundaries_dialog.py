from qtpy import QtCore, QtWidgets

from saenopy.mesh_boundaries import FIXED_FACES


FACE_LABELS = {
    face: face[0].upper() + ("−" if end == 0 else "+")
    for face, (_, end) in FIXED_FACES.items()
}


def describe_fixed_faces(faces):
    return ", ".join(label for face, label in FACE_LABELS.items() if face in faces) or "Off"


class FixedBoundariesDialog(QtWidgets.QDialog):
    preview_changed = QtCore.Signal()

    def __init__(self, parent, selected_faces):
        super().__init__(parent)
        self.setWindowTitle("Fixed boundaries")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Checked faces are held at zero displacement."))
        faces_layout = QtWidgets.QGridLayout()
        layout.addLayout(faces_layout)
        self.faces = {}
        for index, (face, label) in enumerate(FACE_LABELS.items()):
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
