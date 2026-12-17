"""AnimeForge: Vegas-style front end."""
import copy, importlib, json, queue, sys, threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QProcess, QSettings, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDockWidget, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QSlider, QSpinBox,
                               QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import deps
import engine
import filters
import onnx_export

STYLE = """
QWidget{background:#1d1d1d;color:#b9b9b9;font-family:"Segoe UI","Source Sans 3",sans-serif;font-size:12px}
QMainWindow::separator{background:#0e0e0e;width:4px;height:4px}
QMainWindow::separator:hover{background:#2d8ceb}
QDockWidget{color:#e6e6e6}
QDockWidget::title{background:#232323;padding:6px 10px;border-bottom:1px solid #0e0e0e}
QLabel{background:transparent}
QTreeWidget{background:#1d1d1d;border:none;outline:0}
QTreeWidget::item{padding:4px 2px}
QTreeWidget::item:selected{background:#3a3a3a;color:#fff}
QTreeWidget::indicator{width:12px;height:12px;border:1px solid #9a9a9a;border-radius:2px;background:#161616}
QTreeWidget::indicator:checked{background:#2d8ceb;border-color:#2d8ceb}
QListWidget{background:#1d1d1d;border:none;outline:0}
QListWidget::item{padding:4px;border-bottom:1px solid #2a2a2a}
QListWidget::item:selected{background:#3a3a3a;color:#fff}
QPushButton,QToolButton{background:transparent;border:1px solid #4a4a4a;border-radius:4px;padding:4px 12px;color:#d6d6d6}
QPushButton:hover,QToolButton:hover{border-color:#2d8ceb;color:#fff}
QPushButton:pressed{background:#2d8ceb;color:#fff}
QCheckBox::indicator{width:12px;height:12px;border:1px solid #9a9a9a;border-radius:2px;background:#161616}
QCheckBox::indicator:checked{background:#2d8ceb;border-color:#2d8ceb}
QWidget:disabled{color:#5a5a5a}
QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit{background:#161616;border:1px solid #3a3a3a;border-radius:3px;padding:3px 8px;color:#4ea6ff}
QComboBox QAbstractItemView,QMenu{background:#262626;border:1px solid #0e0e0e;color:#d6d6d6}
QMenu::item{padding:5px 22px}
QMenu::item:selected,QMenuBar::item:selected{background:#2d8ceb;color:#fff}
QMenuBar{background:#1d1d1d;border-bottom:1px solid #0e0e0e}
QStatusBar{background:#1d1d1d;border-top:1px solid #0e0e0e}
QSlider::groove:horizontal{height:2px;background:#4a4a4a}
QSlider::sub-page:horizontal{background:#2d8ceb}
QSlider::handle:horizontal{width:10px;height:10px;margin:-5px 0;border-radius:6px;background:#1d1d1d;border:2px solid #2d8ceb}
"""


def qimg(a):
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888).copy()


class Compare(QWidget):
    """A/B view. Both sides share one zoom and pan, so they can never drift apart."""

    def __init__(self):
        super().__init__()
        self.a = self.b = None
        self.zoom, self.pan, self.split, self.mode = 1.0, QPointF(0, 0), 0.5, "Wipe"
        self.drag = None
        self.setMinimumSize(420, 240)

    def set_images(self, a, b):
        self.a, self.b = a, b
        self.update()

    def reset(self):
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.update()

    def _rect(self, pane, img):
        # fitted by its own shape, so a 4x result lines up with its source and a stretch still shows
        w, h = img.width(), img.height()
        s = min(pane.width() / w, pane.height() / h) * self.zoom
        c = pane.center() + self.pan
        return QRectF(c.x() - w * s / 2, c.y() - h * s / 2, w * s, h * s)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#000"))
        if self.a is None:
            p.setPen(QColor("#777"))
            p.drawText(self.rect(), Qt.AlignCenter, "Open a video or image (Ctrl+O)")
            return
        full = QRectF(self.rect())
        x = full.width() * self.split
        if self.mode == "Side by side":
            hw = full.width() / 2
            panes = [(self.a, QRectF(0, 0, hw, full.height()), None), (self.b, QRectF(hw, 0, hw, full.height()), None)]
            x = hw
        else:
            panes = [(self.a, full, QRectF(0, 0, x, full.height())), (self.b, full, QRectF(x, 0, full.width() - x, full.height()))]
        for img, pane, clip in panes:
            if img is None:
                continue
            p.save()
            p.setClipRect(clip or pane)
            r = self._rect(pane, img)
            p.setRenderHint(QPainter.SmoothPixmapTransform, r.width() < img.width() * 2)
            p.drawImage(r, img)
            p.restore()
        p.setPen(QPen(QColor("#ddd"), 1))
        p.drawLine(int(x), 0, int(x), self.height())
        p.drawText(8, 18, "A")
        p.drawText(self.width() - 16, 18, "B")
        p.drawText(8, self.height() - 8, f"zoom {self.zoom:.2f}x  (wheel zoom, drag pan, double-click reset)")

    def wheelEvent(self, e):
        if self.a is None:
            return
        old = self.zoom
        self.zoom = min(64.0, max(0.25, old * 1.2 ** (e.angleDelta().y() / 120)))
        pos, k = e.position(), self.zoom / old
        cx, cy = self.width() / 2, self.height() / 2
        if self.mode == "Side by side":
            cx = self.width() / 4 + (self.width() / 2 if pos.x() > self.width() / 2 else 0)
        rel = pos - QPointF(cx, cy)
        self.pan = rel - (rel - self.pan) * k  # keep the point under the cursor still
        self.update()

    def mousePressEvent(self, e):
        near = self.mode == "Wipe" and abs(e.position().x() - self.width() * self.split) < 8
        self.drag = "split" if near else e.position()

    def mouseMoveEvent(self, e):
        if self.drag == "split":
            self.split = min(1, max(0, e.position().x() / self.width()))
        elif self.drag is not None:
            self.pan += e.position() - self.drag
            self.drag = e.position()
        self.update()

    def mouseReleaseEvent(self, _):
        self.drag = None

    def mouseDoubleClickEvent(self, _):
        self.reset()


class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.count, self.fps, self.pos = 1, 24.0, 0
        self.thumbs, self.regions, self.sel = {}, [], [0, 0]
        self.span, self.left = 1.0, 0.0  # visible frames
        self.setMinimumHeight(130)

    def load(self, count, fps):
        self.count, self.fps, self.pos, self.left, self.span = count, fps, 0, 0.0, float(count)
        self.thumbs, self.sel = {}, [0, count - 1]
        self.update()

    def x(self, n):
        return (n - self.left) / self.span * self.width()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1d1d1d"))
        p.fillRect(0, 0, self.width(), 22, QColor("#232323"))
        step = max(1, int(self.span / self.fps / 8))
        for sec in range(int(self.left / self.fps) // step * step, int((self.left + self.span) / self.fps) + 1, step):
            x = int(self.x(sec * self.fps))
            p.setPen(QColor("#aaa"))
            p.drawLine(x, 14, x, 22)
            p.drawText(x + 3, 13, f"{sec // 3600:02}:{sec % 3600 // 60:02}:{sec % 60:02}")
        track = QRectF(self.x(0), 28, self.x(self.count) - self.x(0), 72)
        p.fillRect(track, QColor("#6e5a9e"))
        right = -1
        for n in sorted(self.thumbs):
            x, img = self.x(n), self.thumbs[n]
            if x >= right and x < self.width():
                p.drawImage(QPointF(x, 32), img)
                right = x + img.width()
        for r in self.regions:
            p.fillRect(QRectF(self.x(r["start"]), 102, self.x(r["end"] + 1) - self.x(r["start"]), 14), QColor("#3f9c6d"))
            p.setPen(QColor("#111"))
            p.drawText(QPointF(self.x(r["start"]) + 3, 113), r["name"])
        p.fillRect(QRectF(self.x(self.sel[0]), 22, self.x(self.sel[1] + 1) - self.x(self.sel[0]), 5), QColor("#6a6a6a"))
        p.setPen(QPen(QColor("#2d8ceb"), 2))
        p.drawLine(int(self.x(self.pos)), 0, int(self.x(self.pos)), self.height())

    def _go(self, e):
        n = int(self.left + e.position().x() / self.width() * self.span)
        self.seek.emit(max(0, min(n, self.count - 1)))

    mousePressEvent = mouseMoveEvent = _go

    def wheelEvent(self, e):
        d = e.angleDelta().y() / 120
        if e.modifiers() & Qt.ShiftModifier:
            self.left -= d * self.span / 10
        else:
            at = self.left + e.position().x() / self.width() * self.span
            new = min(float(self.count), max(min(48.0, self.count), self.span / 1.25 ** d))
            self.left, self.span = at - (at - self.left) * new / self.span, new
        self.left = max(0.0, min(self.left, self.count - self.span))
        self.update()


class EffectTree(QTreeWidget):
    """Effect headers with their settings folded underneath. Drag a header to reorder."""

    def __init__(self, move):
        super().__init__()
        self.move = move
        self.setHeaderHidden(True)
        self.setIndentation(16)
        self.setDragDropMode(QTreeWidget.InternalMove)
        self.setVerticalScrollMode(QTreeWidget.ScrollPerPixel)

    def dropEvent(self, e):
        # reorder our own list and rebuild; letting Qt move rows would drop their widgets
        current = self.currentItem()
        src = self.indexOfTopLevelItem(current) if current else -1
        pos = e.position().toPoint()
        over = self.itemAt(pos)
        if over is None:
            dst = self.topLevelItemCount()
        else:
            below = over.parent() is not None or pos.y() > self.visualItemRect(over).center().y()
            dst = self.indexOfTopLevelItem(over.parent() or over) + below
        e.setDropAction(Qt.IgnoreAction)
        e.accept()
        QTimer.singleShot(0, lambda: self.move(src, dst))


class Requirements(QDialog):
    """Which filter needs which pip package, with a tick box for each one to install."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Settings: plugin requirements")
        self.resize(720, 460)
        col = QVBoxLayout(self)
        col.addWidget(QLabel(f"Packages install with pip into: {sys.executable}"))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Package", "Needed by", "Status"])
        self.tree.setRootIsDecorated(False)
        col.addWidget(self.tree, 2)
        self.log = QPlainTextEdit(readOnly=True)
        col.addWidget(self.log, 1)
        row = QHBoxLayout()
        self.install_btn = QPushButton("Install selected")
        self.install_btn.clicked.connect(lambda _=False: self.install())
        close = QPushButton("Close")
        close.clicked.connect(lambda _=False: self.reject())
        row.addStretch()
        row.addWidget(self.install_btn)
        row.addWidget(close)
        col.addLayout(row)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read)
        self.process.finished.connect(self.install_done)
        self.process.errorOccurred.connect(self.failed)
        self.refresh()

    def refresh(self):
        self.tree.clear()
        for package, use in sorted(deps.table(filters.FILTERS).items()):
            have = deps.installed(package)
            used = use["required"] + [f"{n} (optional)" for n in use["optional"]]
            item = QTreeWidgetItem([package, ", ".join(used),
                                    "Installed" if have else "Missing" if use["required"] else "Not installed"])
            if not have:
                item.setCheckState(0, Qt.Checked if use["required"] else Qt.Unchecked)
            self.tree.addTopLevelItem(item)
        for i in range(3):
            self.tree.resizeColumnToContents(i)

    def selected(self):
        items = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        return [i.text(0) for i in items if i.text(2) != "Installed" and i.checkState(0) == Qt.Checked]

    def install(self):
        packages = self.selected()
        if not packages or self.busy():
            return
        self.install_btn.setEnabled(False)
        self.log.appendPlainText("Installing " + ", ".join(packages) + "…")
        self.process.start(sys.executable, ["-m", "pip", "install", *packages])

    def busy(self):
        return self.process.state() != QProcess.NotRunning

    def read(self):
        self.log.appendPlainText(bytes(self.process.readAllStandardOutput()).decode(errors="replace").rstrip())

    def install_done(self, code, _=None):
        importlib.invalidate_caches()
        self.install_btn.setEnabled(True)
        self.refresh()
        self.log.appendPlainText("Done. Restart AnimeForge to load the new plugins." if code == 0
                                 else "pip failed. The messages above say why.")

    def failed(self, error):
        if error == QProcess.FailedToStart:  # "finished" never fires in this case
            self.install_btn.setEnabled(True)
            self.log.appendPlainText("Couldn't start pip.")

    def reject(self):
        if self.busy():
            self.log.appendPlainText("Still installing; this window can close once pip finishes.")
        else:
            super().reject()


class Signals(QObject):
    preview = Signal(int, object, object)
    thumb = Signal(int, int, object)
    status = Signal(str)
    error = Signal(str)
    done = Signal()


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AnimeForge")
        self.media, self.gen, self.ticket = None, 0, 0
        self.chain, self.models, self.vosr_repo = [], {}, None
        self.closed = set()  # effects whose dropdown is shut
        self.busy, self.stop = False, threading.Event()
        self.preview_reset = False
        self.sig = Signals()
        self.jobs = queue.Queue(maxsize=1)
        self.preview_proc = engine.Processor()

        self.view = Compare()
        self.timeline = Timeline()
        self.timeline.seek.connect(self.goto)
        self.a_box, self.b_box, self.mode_box = QComboBox(), QComboBox(), QComboBox()
        self.mode_box.addItems(["Wipe", "Side by side"])
        self.mode_box.currentTextChanged.connect(lambda t: (setattr(self.view, "mode", t), self.view.reset()))
        self.play_btn = self.button("Play", self.toggle_play)

        bar = QHBoxLayout()
        for w in (QLabel("A"), self.a_box, QLabel("B"), self.b_box, self.mode_box, self.play_btn,
                  self.button("Mark in", lambda: self.mark(0)), self.button("Mark out", lambda: self.mark(1)),
                  self.button("Region from selection", self.add_region), self.button("Clear regions", self.clear_regions)):
            bar.addWidget(w)
        bar.addStretch()
        centre = QWidget()
        col = QVBoxLayout(centre)
        col.addWidget(self.view, 1)
        col.addLayout(bar)
        self.setCentralWidget(centre)

        self.bin = QListWidget()
        self.bin.itemDoubleClicked.connect(lambda i: self.open(i.data(Qt.UserRole)))
        self.dock("Project Media", self.bin, Qt.LeftDockWidgetArea)
        self.dock("Video FX chain (top to bottom)", self.chain_panel(), Qt.RightDockWidgetArea)
        self.list.itemExpanded.connect(lambda it: self.remember_open(it, True))
        self.list.itemCollapsed.connect(lambda it: self.remember_open(it, False))
        self.dock("Timeline", self.timeline, Qt.BottomDockWidgetArea)

        m = self.menuBar().addMenu("File")
        for text, fn, key in [("Open…", self.open_dialog, "Ctrl+O"), ("Render as…", self.render, "Ctrl+M"),
                              ("Test render 5 seconds…", lambda: self.render(test=True), "Ctrl+T"),
                              ("Cancel render", self.stop.set, "Esc"), ("Save chain preset…", self.save_preset, "Ctrl+S"),
                              ("Load chain preset…", self.load_preset, "Ctrl+L")]:
            act = QAction(text, self, shortcut=QKeySequence(key))
            act.triggered.connect(fn)
            m.addAction(act)
        act = QAction("Plugin requirements…", self, shortcut=QKeySequence("Ctrl+,"))
        act.triggered.connect(lambda _=False: self.show_requirements())
        settings = self.menuBar().addMenu("Settings")
        settings.addAction(act)
        clear = QAction("Clear converted ONNX cache", self)
        clear.triggered.connect(lambda _=False: self.clear_onnx_cache())
        settings.addAction(clear)
        self.device_menu = settings.addMenu("Processing device")
        self.device_menu.aboutToShow.connect(self.mark_devices)  # checking is slow, so only when opened
        group = QActionGroup(self)
        self.device_acts = {}
        for key, label in engine.DEVICES.items():
            a = QAction(label, self, checkable=True)
            a.triggered.connect(lambda _=False, k=key: self.choose_device(k))
            group.addAction(a)
            self.device_menu.addAction(a)
            self.device_acts[key] = a
        saved = QSettings("AnimeForge", "AnimeForge").value("device", "auto")
        engine.set_device(saved if saved in engine.DEVICES else "auto")
        self.device_acts[filters.device].setChecked(True)       
        self.missing_btn = QPushButton()
        self.missing_btn.clicked.connect(lambda _=False: self.show_requirements())
        self.statusBar().addPermanentWidget(self.missing_btn)
        self.check_requirements()
        QShortcut(QKeySequence("Space"), self, self.toggle_play)
        QShortcut(QKeySequence("Left"), self, lambda: self.goto(self.timeline.pos - 1))
        QShortcut(QKeySequence("Right"), self, lambda: self.goto(self.timeline.pos + 1))

        self.player = QTimer(self, timeout=self.tick)
        self.debounce = QTimer(self, singleShot=True, interval=150, timeout=self.request_preview)
        self.a_box.currentIndexChanged.connect(self.refresh)
        self.b_box.currentIndexChanged.connect(self.refresh)
        self.sig.preview.connect(self.show_preview)
        self.sig.thumb.connect(lambda g, n, i: g == self.gen and (self.timeline.thumbs.__setitem__(n, i), self.timeline.update()))
        self.sig.status.connect(self.statusBar().showMessage)
        self.sig.error.connect(lambda t: QMessageBox.warning(self, "AnimeForge", t))
        self.sig.done.connect(lambda: setattr(self, "busy", False))
        self.fill_sources()
        threading.Thread(target=self.preview_worker, daemon=True).start()

            # ---- processing device ----
    def mark_devices(self):
        have = engine.available_devices()
        for key, a in self.device_acts.items():
            a.setEnabled(key in have)
            a.setText(engine.DEVICES[key] + ("" if key in have else "  (not installed)"))

    def choose_device(self, key):
        if self.busy:
            self.device_acts[filters.device].setChecked(True)
            return self.sig.error.emit("Wait for the render to finish before switching devices.")
        engine.set_device(key)
        QSettings("AnimeForge", "AnimeForge").setValue("device", key)
        self.device_acts[key].setChecked(True)
        self.preview_reset = True  # cached previews came from the old device
        self.statusBar().showMessage(f"Processing device: {engine.DEVICES[key]}")
        self.refresh()


    # ---- plugin requirements ----
    def check_requirements(self):
        count = len({p for f in filters.FILTERS.values() for p in deps.missing(f)})
        self.missing_btn.setText(f"{count} plugin requirement{'s' if count != 1 else ''} missing")
        self.missing_btn.setVisible(count > 0)

    def show_requirements(self):
        Requirements(self).exec()
        self.check_requirements()
        self.rebuild(self.current_row())

    # ---- layout helpers ----
    def button(self, text, fn):
        b = QPushButton(text)
        b.clicked.connect(lambda _=False: fn())
        b.setFocusPolicy(Qt.NoFocus)
        return b

    def dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        self.addDockWidget(area, d)

    def chain_panel(self):
        w = QWidget()
        col = QVBoxLayout(w)
        add = QToolButton(text="+ Add to chain", popupMode=QToolButton.InstantPopup)
        menu = QMenu(add)
        for name in filters.FILTERS:
            menu.addAction(name, lambda n=name: self.add_step(filters.new_step(n)))
        menu.addSeparator()
        menu.addAction("Upscale model file…", self.add_model)
        menu.addAction("VOSR 2 (images only)…", self.add_vosr)
        add.setMenu(menu)
        self.list = EffectTree(self.move_step)
        self.list.itemChanged.connect(self.toggled)
        remove = QShortcut(QKeySequence.Delete, self.list, self.remove_step)
        remove.setContext(Qt.WidgetWithChildrenShortcut)
        col.addWidget(add)
        col.addWidget(self.list, 1)
        col.addWidget(self.button("Remove", self.remove_step))
        return w

    # ---- chain ----
    def add_step(self, step):
        step["on"] = True
        at = 0 if filters.is_first(step) else len(self.chain)
        self.chain.insert(at, step)
        self.rebuild(at)

    def pick_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Upscale model", "", "Models (*.pth *.safetensors *.ckpt *.pt2 *.onnx)")
        return path

    def load_model(self, path):
        """Check that a model loads and list it. Returns its name, or None."""
        try:
            engine.Model.get(path)  # fail now, not halfway through a render
        except Exception as e:
            self.sig.error.emit(f"Couldn't load that model.\n{e}")
            return None
        name = Path(path).name
        if self.models.get(name, path) != path:
            name = f"{Path(path).parent.name}/{name}"  # same file name in another folder
        self.models[name] = path
        self.fill_sources()
        return name

    def add_model(self):
        path = self.pick_model()
        name = path and self.load_model(path)
        if name:
            self.add_step({"type": "model", "name": name, "path": path})

    def swap_model(self, st, path):
        """Point an existing step at another model, keeping its place and settings."""
        name = path and path != st["path"] and self.load_model(path)
        if name:
            st.update(name=name, path=path)
        row = next((i for i, s in enumerate(self.chain) if s is st), -1)
        # later, because rebuilding destroys the widget that called us; also resets a failed choice
        QTimer.singleShot(0, lambda: self.rebuild(row))

    def add_vosr(self):
        repo = QFileDialog.getExistingDirectory(self, "Folder of your VOSR checkout (weights in preset/ckpts/VOSR2)")
        if not repo:
            return
        if not Path(repo, "inference_vosr_onestep.py").exists():
            return self.sig.error.emit("inference_vosr_onestep.py isn't in that folder.")
        scale, ok = QInputDialog.getInt(self, "VOSR 2", "Upscale factor", 4, 1, 4)
        if ok:
            self.add_step({"type": "vosr2", "name": "VOSR 2 (image only)", "repo": repo, "scale": scale})

    def current_row(self):
        it = self.list.currentItem()
        if it is None:
            return -1
        return self.list.indexOfTopLevelItem(it.parent() or it)

    def rebuild(self, row=-1):
        self.list.blockSignals(True)
        self.list.clear()
        for st in self.chain:
            head = QTreeWidgetItem([st["name"]])
            head.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled)
            head.setCheckState(0, Qt.Checked if st["on"] else Qt.Unchecked)
            self.list.addTopLevelItem(head)
            body = QTreeWidgetItem(head)
            body.setFlags(Qt.ItemIsEnabled)
            self.list.setItemWidget(body, 0, self.settings_for(st))
            head.setExpanded(id(st) not in self.closed)
        self.list.blockSignals(False)
        if 0 <= row < len(self.chain):
            self.list.setCurrentItem(self.list.topLevelItem(row))
        self.refresh()

    def settings_for(self, st):
        """The controls inside one effect's dropdown. Each one edits its own step."""
        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(4, 4, 8, 8)

        def put(key, value):
            st[key] = value
            self.refresh()

        def spin(key, low, high, default):
            x = QSpinBox(minimum=low, maximum=high)
            x.setKeyboardTracking(False)
            x.setValue(int(st.get(key, default)))
            x.valueChanged.connect(lambda v: put(key, v))
            return x

        if st["type"] == "filter":
            lacking = deps.missing(filters.FILTERS[st["name"]])
            if lacking:
                note = QLabel("Needs " + ", ".join(lacking))
                note.setWordWrap(True)
                note.setStyleSheet("color:#f0a840")
                form.addRow(note)
                form.addRow(self.button("Install…", self.show_requirements))
            self.filter_controls(form, st, put, spin)
        elif st["type"] == "model":
            picker = QComboBox()
            picker.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            picker.setMinimumContentsLength(12)
            for name, path in {**self.models, st["name"]: st["path"]}.items():
                picker.addItem(name, path)
                picker.setItemData(picker.count() - 1, path, Qt.ToolTipRole)
            picker.setCurrentIndex(picker.findData(st["path"]))
            picker.setToolTip(st["path"])
            picker.activated.connect(lambda _: self.swap_model(st, picker.currentData()))
            form.addRow("Model", picker)
            form.addRow("", self.button("Browse…", lambda: self.swap_model(st, self.pick_model())))
            tile = spin("tile", 64, 2048, 512)
            tile.setSingleStep(64)
            tile.setToolTip("Lower this if the GPU runs out of memory")
            form.addRow("Tile size", tile)
            if not st["path"].lower().endswith(".onnx"):
                mode = QComboBox()
                mode.addItem("Off (PyTorch)", "off")
                mode.addItem("On, keep converted file", "cached")
                mode.addItem("On, don't keep", "temp")
                mode.setCurrentIndex(mode.findData(st.get("onnx", "off")))
                mode.setToolTip("Converts to ONNX so it can use DirectML. The first run takes longer.")
                mode.activated.connect(lambda _: put("onnx", mode.currentData()))
                form.addRow("Run as ONNX", mode)
                form.addRow("", self.button("Export to ONNX…", lambda: self.export_onnx(st["path"])))
        else:
            form.addRow("Upscale", spin("scale", 1, 4, 4))
        return box

    def filter_controls(self, form, st, put, spin):
        """Build the controls from what the filter declares in filters.py."""
        params = filters.FILTERS[st["name"]].params
        rows = {}

        def grey_out():
            hide = filters.FILTERS[st["name"]].hide
            for key, widget in rows.items():
                when = params[key].when if hasattr(params[key], "when") else None
                if when:
                    on = st[when[0]] == when[1]
                    if hide:
                        form.setRowVisible(widget, on)
                    else:
                        widget.setEnabled(on)
                        label = form.labelForField(widget)
                        if label:
                            label.setEnabled(on)
            # the tree row must grow or shrink with its contents
            QTimer.singleShot(0, self.fit_rows)

        for key, param in params.items():
            label = param.label
            if isinstance(param, filters.Slider):
                widget, slider, number = QWidget(), QSlider(Qt.Horizontal, maximum=100), QLabel()
                row = QHBoxLayout(widget)
                row.setContentsMargins(0, 0, 0, 0)
                slider.setValue(round(st[key] * 100))
                number.setNum(slider.value())
                number.setMinimumWidth(28)
                slider.valueChanged.connect(lambda v, k=key, n=number: (n.setNum(v), put(k, v / 100)))
                row.addWidget(slider)
                row.addWidget(number)
            elif isinstance(param, filters.Float):
                widget = QDoubleSpinBox(minimum=param.low, maximum=param.high, singleStep=param.step)
                widget.setKeyboardTracking(False)
                widget.setValue(st[key])
                widget.valueChanged.connect(lambda v, k=key: put(k, round(v, 2)))
            elif isinstance(param, filters.Int):
                widget = spin(key, param.low, param.high, param.default)
            elif isinstance(param, filters.Bool):
                widget, label = QCheckBox(param.label), ""
                widget.setChecked(st[key])
                widget.toggled.connect(lambda v, k=key: put(k, v))
            else:
                widget = QComboBox()
                for text, value in param.options.items():
                    widget.addItem(text, value)
                widget.setCurrentIndex(widget.findData(st[key]))
                widget.activated.connect(lambda _, k=key, w=widget: (put(k, w.currentData()), grey_out()))
            rows[key] = widget
            form.addRow(label, widget)
        grey_out()

    def fit_rows(self):
        for i in range(self.list.topLevelItemCount()):
            body = self.list.topLevelItem(i).child(0)
            widget = body and self.list.itemWidget(body, 0)
            if widget:
                body.setSizeHint(0, widget.sizeHint())
        self.list.scheduleDelayedItemsLayout()

    def export_onnx(self, src):
        if self.busy:
            return self.sig.error.emit("Wait for the current job to finish first.")
        dst, _ = QFileDialog.getSaveFileName(self, "Export to ONNX", str(Path(src).with_suffix(".onnx")), "ONNX (*.onnx)")
        if not dst:
            return
        if not dst.lower().endswith(".onnx"):
            dst += ".onnx"
        self.busy = True
        self.sig.status.emit("Converting to ONNX…")

        def work():
            try:
                with engine.Model._lock:  # one conversion at a time
                    onnx_export.write(dst, onnx_export.convert(src))
                self.sig.status.emit(f"Saved {dst}")
            except Exception as e:
                self.sig.status.emit("ONNX export failed")
                self.sig.error.emit(str(e))
            finally:
                self.sig.done.emit()

        threading.Thread(target=work, daemon=True).start()

    def clear_onnx_cache(self):
        onnx_export.clear_cache()
        self.statusBar().showMessage("Converted ONNX files deleted.")


    def move_step(self, src, dst):
        """Move step src so it lands before what is now at index dst."""
        if not 0 <= src < len(self.chain):
            return
        step = self.chain.pop(src)
        dst -= dst > src
        self.chain.insert(dst, step)
        self.rebuild(dst)

    def toggled(self, item, _=0):
        i = self.list.indexOfTopLevelItem(item)
        if 0 <= i < len(self.chain):
            self.chain[i]["on"] = item.checkState(0) == Qt.Checked
            self.refresh()

    def remember_open(self, item, is_open):
        i = self.list.indexOfTopLevelItem(item)
        if 0 <= i < len(self.chain):
            (self.closed.discard if is_open else self.closed.add)(id(self.chain[i]))

    def remove_step(self):
        i = self.current_row()
        if i >= 0:
            del self.chain[i]
            self.rebuild(min(i, len(self.chain) - 1))

    def fill_sources(self):
        for box, default in ((self.a_box, "Original"), (self.b_box, "Chain")):
            cur = box.currentText() or default
            box.blockSignals(True)
            box.clear()
            box.addItems(["Original", "Chain"] + [f"Chain using {m}" for m in self.models])
            box.setCurrentText(cur)
            box.blockSignals(False)

    def side_chain(self, choice, n):
        if choice == "Original":
            return []
        chain = copy.deepcopy(engine.chain_for(n, self.chain, self.timeline.regions))
        if choice.startswith("Chain using "):
            name = choice[len("Chain using "):]
            old = next((s for s in chain if s["type"] == "model"), {})
            swap = {**old, "type": "model", "name": name, "path": self.models[name], "on": True}
            at = next((i for i, s in enumerate(chain) if s["type"] in ("model", "vosr2")), len(chain))
            chain = [s for s in chain if s["type"] == "filter"]
            chain.insert(at, swap)
        return chain

    # ---- media and preview ----
    def open_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Open media")
        for p in reversed(paths):
            self.open(p)

    def open(self, path):
        try:
            media = engine.Media(path)
            media.frame(0)
        except Exception as e:
            return self.sig.error.emit(f"Couldn't open {path}\n{e}")
        if self.player.isActive():
            self.toggle_play()
        if path not in [self.bin.item(i).data(Qt.UserRole) for i in range(self.bin.count())]:
            it = QListWidgetItem(Path(path).name)
            it.setData(Qt.UserRole, path)
            self.bin.addItem(it)
        self.media = media
        self.gen += 1
        self.timeline.regions = []
        self.timeline.load(media.count, float(media.fps))
        self.view.reset()
        self.goto(0)
        if not media.is_image:
            threading.Thread(target=self.thumb_worker, args=(path, self.gen), daemon=True).start()

    def thumb_worker(self, path, gen):
        try:
            m = engine.Media(path, cache=1)
            for i in range(60):
                if gen != self.gen:
                    return
                n = i * m.count // 60
                self.sig.thumb.emit(gen, n, qimg(m.frame(n)).scaledToHeight(64, Qt.SmoothTransformation))
        except Exception as e:
            if gen == self.gen:
                self.sig.status.emit(f"thumbnails: {e}")

    def goto(self, n):
        if not self.media:
            return
        t = self.timeline
        t.pos = max(0, min(n, t.count - 1))
        if t.pos < t.left or t.pos > t.left + t.span:
            t.left = max(0.0, min(float(t.pos), t.count - t.span))
        t.update()
        img = qimg(self.media.frame(t.pos))
        self.view.set_images(img, img)
        self.refresh()

    def refresh(self):
        self.ticket += 1  # anything in flight is now stale
        if self.media and not self.player.isActive():
            self.debounce.start()

    def request_preview(self):
        if not self.media or self.busy:
            return
        n = self.timeline.pos
        job = (self.ticket, self.media.frame(n), self.side_chain(self.a_box.currentText(), n),
               self.side_chain(self.b_box.currentText(), n), self.media.is_image, self.media.path, n)
        try:
            self.jobs.get_nowait()  # only the newest request matters
        except queue.Empty:
            pass
        self.jobs.put(job)

    def preview_worker(self):
        cache = {}
        while True:
            ticket, img, ca, cb, still, path, n = self.jobs.get()
            if ticket != self.ticket:
                continue
            if self.preview_reset:
                self.preview_reset = False
                cache.clear()
            try:
                converting = any(s.get("onnx", "off") != "off" for s in ca + cb)
                self.sig.status.emit("Processing preview… (converting to ONNX can take a while)" if converting
                                     else "Processing preview…")
                engine.last_device = ""
                out = []
                for c in (ca, cb):
                    temporal = not still and any(map(filters.is_temporal, c))
                    key = (hash(img.tobytes()), json.dumps(c, sort_keys=True), (path, n) if temporal else None)
                    if key not in cache:
                        if len(cache) >= 6:
                            cache.pop(next(iter(cache)))
                        cache[key] = qimg(self.preview_proc.temporal(path, n, c) if temporal
                                          else self.preview_proc.run(img, c, still))
                    out.append(cache[key])
                self.sig.preview.emit(ticket, *out)
                ran = f"  |  model ran on {engine.last_device}" if engine.last_device else ""
                self.sig.status.emit(f"B: {out[1].width()}x{out[1].height()}{ran}")
            except Exception as e:
                self.sig.status.emit(f"Preview failed: {e}")

    def show_preview(self, ticket, a, b):
        if ticket == self.ticket:
            self.view.set_images(a, b)

    def toggle_play(self):
        if self.player.isActive():
            self.player.stop()
            self.play_btn.setText("Play")
            self.refresh()
        elif self.media and not self.media.is_image:
            self.ticket += 1
            self.play_btn.setText("Pause")
            self.player.start(int(1000 / float(self.media.fps)))

    def tick(self):
        if self.timeline.pos >= self.timeline.count - 1:
            return self.toggle_play()
        self.goto(self.timeline.pos + 1)

    # ---- regions, presets, render ----
    def mark(self, i):
        s = self.timeline.sel
        s[i] = self.timeline.pos
        if s[0] > s[1]:
            s[1 - i] = s[i]
        self.timeline.update()

    def add_region(self):
        a, b = self.timeline.sel
        name, ok = QInputDialog.getText(self, "Region", "Name (gets a copy of the current chain)")
        if ok:
            self.timeline.regions.insert(0, {"name": name or "Region", "start": a, "end": b, "chain": copy.deepcopy(self.chain)})
            self.timeline.update()
            self.statusBar().showMessage("Region saved. Its frames keep this chain even if you edit the stack.")

    def clear_regions(self):
        self.timeline.regions = []
        self.timeline.update()
        self.refresh()

    def save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", "chain.json", "Preset (*.json)")
        if path:
            Path(path).write_text(json.dumps(self.chain, indent=2))

    def load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", "", "Preset (*.json)")
        if not path:
            return
        try:
            chain = json.loads(Path(path).read_text())
            chain = [filters.upgrade(s) for s in chain]
            for s in chain:
                assert s["type"] in ("filter", "model", "vosr2") and "name" in s and "on" in s
                assert s["type"] != "filter" or filters.valid(s)
                assert s["type"] != "model" or 64 <= int(s.get("tile", 512)) <= 2048
                assert s.get("onnx", "off") in ("off", "cached", "temp")
                assert s["type"] != "vosr2" or 1 <= int(s["scale"]) <= 4
        except Exception:
            return self.sig.error.emit("That isn't a chain preset.")
        # a preset can point at model files and script folders, which run code: ask first
        ext = [s.get("path") or s.get("repo") for s in chain if s["type"] in ("model", "vosr2")]
        if ext and QMessageBox.question(self, "Trust this preset?", "It loads:\n" + "\n".join(map(str, ext))) != QMessageBox.Yes:
            return
        self.chain = chain
        self.models.update({s["name"]: s["path"] for s in chain if s["type"] == "model"})
        self.fill_sources()
        self.rebuild()

    def render(self, test=False):
        if not self.media or self.busy:
            return
        src, img = self.media.path, self.media.is_image
        stem = Path(src).with_suffix("")
        default = f"{stem}_{'test' if test else 'forge'}{'.png' if img else '.mkv'}"
        dst, _ = QFileDialog.getSaveFileName(self, "Render as", default, "PNG (*.png)" if img else "Matroska (*.mkv)")
        if not dst:
            return
        if Path(dst).resolve() == Path(src).resolve():
            return self.sig.error.emit("Pick a different name so the source isn't overwritten.")
        if self.player.isActive():
            self.toggle_play()
        first = self.timeline.pos if test and not img else 0
        last = first + int(5 * self.media.fps) - 1 if test and not img else None
        args = (src, dst, copy.deepcopy(self.chain), copy.deepcopy(self.timeline.regions))
        total = self.media.count
        self.busy = True
        self.stop.clear()

        def work():
            def progress(done, n, secs):
                self.sig.status.emit(f"Rendering {done}/{n}  ({done / max(secs, .001):.2f} fps)")
            try:
                r = engine.export(*args, first=first, last=last, progress=progress, cancel=self.stop.is_set)
                msg = f"Done: {r['frames']} frames, {r['reused']} reused, {r['seconds']:.1f}s"
                if test and not img:
                    k = total / r["source_frames"]
                    msg += f". Full render estimate: {r['seconds'] * k / 60:.0f} min, {Path(dst).stat().st_size * k / 1e9:.2f} GB"
                self.sig.status.emit(msg)
            except Exception as e:
                self.sig.error.emit(str(e))
            finally:
                self.sig.done.emit()

        threading.Thread(target=work, daemon=True).start()

    def closeEvent(self, e):
        self.stop.set()
        self.gen += 1
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Main()
    w.resize(1400, 850)
    w.show()
    if len(sys.argv) > 1:
        w.open(sys.argv[1])
    sys.exit(app.exec())
