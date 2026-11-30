"""
AMT - Computer Vision App
=========================
PyQt5 desktop app for the Intel scene-classification project
(buildings / forest / glacier / mountain / sea / street).

Features
--------
* Upload an image (button or drag & drop)          -> shown in the viewer
* Canny edge preview with live Low / High sliders
* Model selection combo box (every model in ./models)
* Prediction: class + confidence + probability bar for every class
* Ensemble (advanced challenge): weighted soft-voting over all stored models,
  with each model's individual vote shown underneath
* Image info: shape, dimensions, file size, ... and the full path at the bottom

Models are described in models/models_config.json. Any extra .h5 / .keras
file dropped into ./models is picked up automatically with default settings.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# TensorFlow MUST be imported before PyQt5 on Windows: PyQt5 ships its own
# MSVC runtime DLLs, and if they load first TensorFlow fails with
# "DLL load failed while importing _pywrap_tensorflow_internal".
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# oneDNN makes single-image inference pathologically slow on some CPUs
# (VGG-19: ~75 s per image with it, ~0.1 s without), so turn it off.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
try:
    from tensorflow.keras.models import load_model
    TF_ERROR = None
except Exception as _e:  # noqa: BLE001 - app still opens, Predict shows the error
    load_model, TF_ERROR = None, f"{type(_e).__name__}: {_e}"

from PyQt5 import uic
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QProgressBar)

BASE_DIR = Path(__file__).resolve().parent
UI_FILE = BASE_DIR / "app.ui"
MODELS_DIR = BASE_DIR / "models"
CONFIG_FILE = MODELS_DIR / "models_config.json"

DEFAULT_CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
ENSEMBLE_NAME = "★ Ensemble (all models)"
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;All Files (*)"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
#  Models                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    name: str
    path: Path
    input_size: tuple = None      # (width, height); None -> read from the model
    color: str = "rgb"            # "rgb" or "bgr" - channel order used in training
    scale: float = 255.0          # pixels are divided by this (1.0 = raw 0..255)
    weight: float = 1.0           # ensemble weight (e.g. validation accuracy)
    extra: dict = field(default_factory=dict)


class ModelRegistry:
    """Reads the config, lazily loads Keras models and runs predictions."""

    def __init__(self, models_dir=MODELS_DIR, config_file=CONFIG_FILE):
        self.models_dir = Path(models_dir)
        self.classes = list(DEFAULT_CLASSES)
        self.specs = []
        self.ensemble_power = 1.0     # weights are raised to this power
        self._cache = {}
        self._load_config(Path(config_file))

    # ---- discovery -------------------------------------------------------- #
    def _load_config(self, config_file):
        known = set()
        if config_file.exists():
            cfg = json.loads(config_file.read_text(encoding="utf-8"))
            self.classes = cfg.get("classes", self.classes)
            self.ensemble_power = float(cfg.get("ensemble_power", 1.0))
            for m in cfg.get("models", []):
                path = self.models_dir / m["file"]
                known.add(path.resolve())
                if not path.exists():
                    continue
                size = m.get("input_size")
                self.specs.append(ModelSpec(
                    name=m.get("name", path.stem),
                    path=path,
                    input_size=tuple(size) if size else None,
                    color=m.get("color", "rgb").lower(),
                    scale=float(m.get("scale", 255.0)),
                    weight=float(m.get("weight", 1.0)),
                ))
        # Any other model file in the folder -> defaults
        if self.models_dir.exists():
            for p in sorted(self.models_dir.iterdir()):
                if p.suffix.lower() in (".h5", ".keras") and p.resolve() not in known:
                    self.specs.append(ModelSpec(name=p.stem, path=p))

    def names(self):
        return [s.name for s in self.specs]

    def spec(self, name):
        return next(s for s in self.specs if s.name == name)

    # ---- loading / inference ---------------------------------------------- #
    def _model(self, spec):
        if spec.name not in self._cache:
            if load_model is None:
                raise RuntimeError("TensorFlow could not be loaded "
                                   "(pip install tensorflow):\n" + str(TF_ERROR)[:500])
            model = load_model(str(spec.path), compile=False)
            if spec.input_size is None:
                h, w = model.input_shape[1:3]
                spec.input_size = (w or 100, h or 100)
            self._cache[spec.name] = model
        return self._cache[spec.name]

    @staticmethod
    def preprocess(spec, bgr_image):
        w, h = spec.input_size
        img = cv2.resize(bgr_image, (int(w), int(h)))   # same as training
        if spec.color == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype("float32") / spec.scale
        return np.expand_dims(img, axis=0)

    def predict(self, name, bgr_image):
        spec = self.spec(name)
        model = self._model(spec)
        probs = np.asarray(model.predict(self.preprocess(spec, bgr_image), verbose=0)[0],
                           dtype="float64")
        if probs.shape[0] != len(self.classes):
            raise ValueError(f"'{name}' outputs {probs.shape[0]} classes, "
                             f"expected {len(self.classes)}.")
        return probs

    def predict_ensemble(self, bgr_image):
        """Weighted soft voting: average of each model's probability vector,
        weight = accuracy ** ensemble_power (stronger models count more)."""
        votes, total, weights = [], None, 0.0
        for spec in self.specs:
            try:
                probs = self.predict(spec.name, bgr_image)
            except ValueError as e:          # incompatible model -> skip it
                votes.append((spec.name, None, str(e)))
                continue
            votes.append((spec.name, probs, None))
            wt = spec.weight ** self.ensemble_power
            total = probs * wt if total is None else total + probs * wt
            weights += wt
        if total is None:
            raise RuntimeError("No compatible model could be used for the ensemble.")
        return total / weights, votes


# --------------------------------------------------------------------------- #
#  Background worker (keeps the UI responsive while TensorFlow works)         #
# --------------------------------------------------------------------------- #
class Worker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args

    def run(self):
        try:
            self.done.emit(self.fn(*self.args))
        except Exception as e:  # noqa: BLE001 - shown to the user
            self.failed.emit(f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
#  Main window                                                                #
# --------------------------------------------------------------------------- #
STYLE = """
* { font-family: "Segoe UI", "Arial"; }
QMainWindow, QWidget#centralwidget { background: #FBF7F5; }
QLabel { color: #2B2B2B; font-size: 10pt; }
QLabel#titleLabel { font-size: 20pt; font-weight: 600; color: #1F1F1F; }
QLabel#subtitleLabel { font-size: 9.5pt; color: #8A7F7B; }

QScrollArea#sidebarScroll { border: none; background: #DADADA; border-radius: 10px; }
QWidget#sidebar { background: #DADADA; border-radius: 10px; }

QPushButton {
    background: #CD6E6E; color: white; border: none; border-radius: 6px;
    padding: 7px; font-size: 11pt; font-weight: 500;
}
QPushButton:hover   { background: #BF5B5B; }
QPushButton:pressed { background: #A84B4B; }
QPushButton:checked { background: #8F3F3F; }
QPushButton:disabled { background: #D9A9A9; color: #F4E9E9; }
QPushButton#btnInfo { background: #79A86F; }
QPushButton#btnInfo:hover { background: #6A9861; }
QPushButton#btnPredict { background: #B84F4F; font-weight: 600; }

QFrame#modelBox { background: #CD6E6E; border-radius: 8px; }
QFrame#modelBox QLabel { color: white; }
QLabel#lblModel { font-weight: 600; }
QLabel#lblClass { font-size: 15pt; font-weight: 700; padding: 0; }
QLabel#lblVotes { font-size: 8.5pt; color: #FFECEC; }
QComboBox {
    background: white; border: none; border-radius: 5px; padding: 6px 8px;
    font-size: 10pt; color: #2B2B2B;
}
QComboBox QAbstractItemView { background: white; selection-background-color: #F2C9C9;
                              selection-color: #2B2B2B; }

QProgressBar {
    background: rgba(255,255,255,0.35); border: none; border-radius: 5px;
    height: 20px; text-align: center; color: white; font-weight: 600;
}
QProgressBar::chunk { background: #FFFFFF; border-radius: 5px; }
QProgressBar#barConfidence::chunk { background: #4E8C46; }
QProgressBar[mini="true"] { max-height: 10px; border-radius: 4px; }
QProgressBar[mini="true"]::chunk { background: rgba(255,255,255,0.92); border-radius: 4px; }

QLineEdit {
    background: #E9D3D3; border: none; border-radius: 4px; padding: 4px;
    color: #2B2B2B; font-size: 10pt;
}
QLabel#lblPath { font-weight: 700; font-size: 11pt; padding: 0 6px; }
QLineEdit#linePath { background: #DADADA; }

QFrame#viewerFrame { background: #D6EEF2; border-radius: 10px; }
QLabel#imageLabel { color: #6F9BA3; font-size: 13pt; }
QFrame#viewerFrame[drag="true"] { background: #BFE3EA; border: 2px dashed #6F9BA3; }

QFrame#cannyFrame QLabel { font-size: 9pt; color: #555; }
QSlider::groove:horizontal { height: 4px; background: #BDBDBD; border-radius: 2px; }
QSlider::handle:horizontal { background: #CD6E6E; width: 14px; margin: -6px 0; border-radius: 7px; }
QStatusBar { color: #6B6B6B; }
QScrollBar:vertical { background: transparent; width: 6px; margin: 4px 0; }
QScrollBar::handle:vertical { background: #B5B5B5; border-radius: 3px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
"""


class CVApp(QMainWindow):
    def __init__(self, registry=None):
        super().__init__()
        uic.loadUi(str(UI_FILE), self)
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)

        self.registry = registry or ModelRegistry()
        self.image = None          # original BGR image (numpy)
        self.image_path = None
        self.worker = None
        self.prob_rows = []

        # signals
        self.btnUpload.clicked.connect(self.browse_image)
        self.btnCanny.toggled.connect(self.refresh_view)
        self.sliderLow.valueChanged.connect(self._on_threshold)
        self.sliderHigh.valueChanged.connect(self._on_threshold)
        self.btnPredict.clicked.connect(self.predict)
        self.btnInfo.clicked.connect(self.show_image_info)
        self.comboModel.currentIndexChanged.connect(self._clear_result)

        self._populate_models()
        self._build_prob_rows()
        self._clear_result()
        self.cannyFrame.setVisible(False)
        self.btnCanny.toggled.connect(self.cannyFrame.setVisible)

    # ---- setup ------------------------------------------------------------ #
    def _populate_models(self):
        names = self.registry.names()
        self.comboModel.clear()
        if not names:
            self.comboModel.addItem("No models found in ./models")
            self.comboModel.setEnabled(False)
            self.statusbar.showMessage(
                "No model weights found - put .h5/.keras files in the 'models' folder "
                "(or run train_models.py).")
            return
        self.comboModel.addItems(names)
        if len(names) > 1:
            self.comboModel.insertSeparator(len(names))
            self.comboModel.addItem(ENSEMBLE_NAME)
            self.comboModel.setCurrentIndex(self.comboModel.count() - 1)
        self.statusbar.showMessage(f"{len(names)} model(s) available.")

    def _build_prob_rows(self):
        for cls in self.registry.classes:
            row = QHBoxLayout()
            name = QLabel(cls.capitalize())
            name.setMinimumWidth(70)
            name.setStyleSheet("font-size: 8.5pt;")
            bar = QProgressBar()
            bar.setProperty("mini", True)
            bar.setMaximum(1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            val = QLabel("")
            val.setMinimumWidth(42)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val.setStyleSheet("font-size: 8.5pt;")
            row.addWidget(name)
            row.addWidget(bar, 1)
            row.addWidget(val)
            self.probsLayout.addLayout(row)
            self.prob_rows.append((name, bar, val))

    # ---- image loading ---------------------------------------------------- #
    def browse_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image File", "", IMAGE_FILTER)
        if path:
            self.load_image(path)

    def load_image(self, path):
        # np.fromfile + imdecode also works with non-ASCII (e.g. Arabic) paths
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if img is None:
            QMessageBox.warning(self, "Invalid image", f"Could not read:\n{path}")
            return
        self.image, self.image_path = img, path
        h, w = img.shape[:2]
        self.lineShape.setText(str(img.shape))
        self.lineDim.setText(f"{img.ndim}D")
        self.linePath.setText(path)
        self.linePath.setCursorPosition(0)
        self._clear_result()
        self.refresh_view()
        self.statusbar.showMessage(f"Loaded {os.path.basename(path)}  ({w}×{h})")

    # ---- view / canny ----------------------------------------------------- #
    def _on_threshold(self):
        low, high = self.sliderLow.value(), self.sliderHigh.value()
        self.lblLowVal.setText(str(low))
        self.lblHighVal.setText(str(high))
        if self.btnCanny.isChecked():
            self.refresh_view()

    def canny(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, self.sliderLow.value(), self.sliderHigh.value())
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    def refresh_view(self, *_):
        if self.image is None:
            return
        img = self.canny(self.image) if self.btnCanny.isChecked() else self.image
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.imageLabel.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.imageLabel.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_view()

    # ---- drag & drop ------------------------------------------------------ #
    def _drop_path(self, event):
        urls = event.mimeData().urls()
        if urls:
            p = urls[0].toLocalFile()
            if Path(p).suffix.lower() in IMAGE_EXTS:
                return p
        return None

    def _set_drag_style(self, on):
        self.viewerFrame.setProperty("drag", on)
        self.viewerFrame.style().unpolish(self.viewerFrame)
        self.viewerFrame.style().polish(self.viewerFrame)

    def dragEnterEvent(self, event):
        if self._drop_path(event):
            event.acceptProposedAction()
            self._set_drag_style(True)

    def dragLeaveEvent(self, event):
        self._set_drag_style(False)

    def dropEvent(self, event):
        self._set_drag_style(False)
        path = self._drop_path(event)
        if path:
            self.load_image(path)

    # ---- prediction ------------------------------------------------------- #
    def _clear_result(self, *_):
        self.lblClass.setText("—")
        self.barConfidence.setValue(0)
        self.barConfidence.setFormat("Confidence")
        self.lblVotes.setText("")
        for _, bar, val in self.prob_rows:
            bar.setValue(0)
            val.setText("")

    def predict(self):
        if self.image is None:
            QMessageBox.information(self, "No image", "Please upload an image first.")
            return
        if not self.registry.specs:
            QMessageBox.warning(
                self, "No models",
                f"No model weights were found in:\n{self.registry.models_dir}\n\n"
                "Copy your saved .h5/.keras models there (see README.md).")
            return
        choice = self.comboModel.currentText()
        if choice == ENSEMBLE_NAME:
            job = (self.registry.predict_ensemble, self.image)
        else:
            job = (lambda n, im: (self.registry.predict(n, im), None), choice, self.image)

        self._set_busy(True, f"Predicting with {choice} ...")
        self.worker = Worker(*job)
        self.worker.done.connect(self._show_result)
        self.worker.failed.connect(self._show_error)
        self.worker.start()

    def _set_busy(self, busy, msg=""):
        for w in (self.btnPredict, self.btnUpload, self.comboModel):
            w.setEnabled(not busy)
        self.btnPredict.setText("Predicting…" if busy else "Predict")
        if busy:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()
        if msg:
            self.statusbar.showMessage(msg)

    def _show_result(self, result):
        self._set_busy(False)
        probs, votes = result
        classes = self.registry.classes
        idx = int(np.argmax(probs))
        conf = float(probs[idx]) * 100

        self.lblClass.setText(classes[idx].capitalize())
        self.barConfidence.setValue(int(round(conf * 10)))
        self.barConfidence.setFormat(f"Confidence: {conf:.2f} %")

        for (name, bar, val), p in zip(self.prob_rows, probs):
            bar.setValue(int(round(p * 1000)))
            val.setText(f"{p * 100:.1f}%")
            bold = "font-weight: 700;" if name.text().lower() == classes[idx] else ""
            name.setStyleSheet(f"font-size: 8.5pt; {bold}")

        if votes:
            lines, agree, used = [], 0, 0
            for model_name, p, err in votes:
                if p is None:
                    lines.append(f"• {model_name}: skipped")
                    continue
                used += 1
                j = int(np.argmax(p))
                agree += j == idx
                lines.append(f"• {model_name}: {classes[j]} ({p[j] * 100:.1f}%)")
            self.lblVotes.setText(f"Votes – {agree}/{used} models agree\n" + "\n".join(lines))
        else:
            self.lblVotes.setText("")
        self.statusbar.showMessage(
            f"Prediction: {classes[idx]}  ({conf:.2f} %)  —  {self.comboModel.currentText()}")

    def _show_error(self, msg):
        self._set_busy(False)
        self.statusbar.showMessage("Prediction failed.")
        QMessageBox.critical(self, "Prediction error", msg)

    # ---- image info ------------------------------------------------------- #
    def show_image_info(self):
        if self.image is None:
            QMessageBox.information(self, "Image info", "Please upload an image first.")
            return
        img = self.image
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        b, g, r = (img.reshape(-1, c).mean(axis=0) if c == 3 else (img.mean(),) * 3)
        size_kb = os.path.getsize(self.image_path) / 1024
        QMessageBox.information(self, "Image info", "\n".join([
            f"File:  {os.path.basename(self.image_path)}",
            f"Size on disk:  {size_kb:,.1f} KB",
            f"Shape:  {img.shape}",
            f"Dimensions:  {img.ndim}D  —  {w} × {h} px, {c} channel(s)",
            f"Pixels:  {h * w:,}",
            f"Data type:  {img.dtype}",
            f"Min / Max:  {img.min()} / {img.max()}",
            f"Mean (R, G, B):  {r:.1f}, {g:.1f}, {b:.1f}",
        ]))


def main():
    app = QApplication(sys.argv)
    window = CVApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
