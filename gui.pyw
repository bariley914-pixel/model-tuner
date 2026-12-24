"""Model Tuner: the desktop app. Runs tune.py in the background and turns its events into a normal window.

Start it with pythonw.exe (no console):  pythonw gui.pyw
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from html import escape
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPen, QPixmap,
                           QTextCursor)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog,
                               QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTextBrowser, QToolButton,
                               QVBoxLayout, QWidget, QCheckBox)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tuner import lmstudio  # noqa: E402
from tuner.common import NO_WINDOW, RUNS, STRENGTH  # noqa: E402

APP_NAME = "Model Tuner"
APP_ID = "SXStudio.ModelTuner"
ICON = ROOT / "assets" / "model-tuner.ico"
# The console python next to pythonw, so tune.py's children share one hidden console (needed for Cancel).
PY = str(Path(sys.executable).with_name("python.exe")) if os.name == "nt" else sys.executable

STAGES = [
    ("model", "Read model"),
    ("spec", "Behavior spec"),
    ("data", "Training data"),
    ("review", "Review examples"),
    ("train", "Train"),
    ("export", "Export GGUF"),
    ("test", "Test"),
]
STAGE_INDEX = {k: i for i, (k, _) in enumerate(STAGES)}
SUBSTAGE_LABEL = {"prompts": "Writing prompts", "responses": "Writing answers", "grading": "Grading answers",
                  "train": "Training"}
STRENGTH_TEXT = {
    "light": "300 examples, 1 epoch. Quick; a gentle nudge.",
    "medium": "700 examples, 2 epochs. The usual choice.",
    "heavy": "1500 examples, 3 epochs. Bakes it in hard, but may make the model worse at other things.",
}
EXAMPLES = ["answer in one short sentence, no fluff",
            "always reply as JSON with keys summary and action",
            "talk like a grizzled industrial maintenance tech"]
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TQDM_STEP = re.compile(r"(\d+)/(\d+) \[")
NOISE = re.compile(r"warn|deprecat|^\s*$|^\s*warnings\.|it/s\]|s/it\]|^[\s\W]*$", re.I)


# ---------------------------------------------------------------- helpers

def accent() -> QColor:
    pal = QApplication.palette()
    role = getattr(QPalette.ColorRole, "Accent", QPalette.ColorRole.Highlight)
    return pal.color(role)


def dot_icon(kind: str, size: int = 20) -> QIcon:
    """Stage markers: pending ring, active ring+dot, done filled check, failed filled cross."""
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    a = accent()
    grey = QApplication.palette().color(QPalette.ColorRole.PlaceholderText)
    r = size / 2 - 2
    c = size / 2
    if kind == "pending":
        p.setPen(QPen(grey, 1.5))
        p.drawEllipse(QRectF(c - r, c - r, 2 * r, 2 * r))
    elif kind == "active":
        p.setPen(QPen(a, 2))
        p.drawEllipse(QRectF(c - r, c - r, 2 * r, 2 * r))
        p.setBrush(a)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QRectF(c - r / 2.4, c - r / 2.4, r / 1.2, r / 1.2))
    else:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#c42b1c") if kind == "failed" else a)
        p.drawEllipse(QRectF(c - r, c - r, 2 * r, 2 * r))
        p.setPen(QPen(Qt.white, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if kind == "failed":
            p.drawLine(QPointF(c - 3, c - 3), QPointF(c + 3, c + 3))
            p.drawLine(QPointF(c + 3, c - 3), QPointF(c - 3, c + 3))
        else:
            p.drawPolyline([QPointF(c - 4, c), QPointF(c - 1, c + 3), QPointF(c + 4, c - 3)])
    p.end()
    return QIcon(pm)



def heading(text: str, size: int = 20) -> QLabel:
    lab = QLabel(text)
    f = lab.font()
    f.setPointSizeF(size)
    f.setWeight(QFont.DemiBold)
    lab.setFont(f)
    return lab


def muted(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setForegroundRole(QPalette.ColorRole.PlaceholderText)
    return lab


def open_path(path: str | Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def show_in_explorer(path: str | Path) -> None:
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(Path(path))])
    else:
        open_path(Path(path).parent)


# ---------------------------------------------------------------- LM Studio

def send_to_lmstudio(parent: QWidget, gguf: str | Path) -> None:
    """Show a tuned GGUF in LM Studio as model-tuner/<run>, through a hard link (no copy; see tuner/lmstudio.py)."""
    src = Path(gguf)
    if not src.exists():
        QMessageBox.warning(parent, APP_NAME, f"The GGUF file is missing:\n{src}")
        return
    settings = QSettings("SXStudio", "ModelTuner")
    base = lmstudio.models_dir() or (Path(settings.value("lmstudio_dir", "")) if settings.value("lmstudio_dir") else None)
    if not base or not base.is_dir():
        picked = QFileDialog.getExistingDirectory(parent, "Choose LM Studio's models folder")
        if not picked:
            return
        base = Path(picked)
        settings.setValue("lmstudio_dir", str(base))
    try:
        dest = lmstudio.link(src, base)
    except OSError as e:
        hint = ("\n\nHard links only work on the same drive: LM Studio's models folder and the tuner's runs "
                "folder must both be on it." if getattr(e, "winerror", None) == 17 else "")
        QMessageBox.critical(parent, APP_NAME, f"Couldn't link the model into LM Studio:\n{e}{hint}")
        return
    run = src.parent.name
    box = QMessageBox(QMessageBox.Information, APP_NAME,
                      f"In LM Studio it's under My Models as model-tuner/{run} (refresh My Models if it isn't).\n\n"
                      "It's a hard link, not a copy: no extra space, and deleting it in LM Studio removes only "
                      "the link. Self-improve updates the link when it saves a new best.\n\n"
                      "Leave the system prompt empty: the behavior is trained in.", parent=parent)
    reveal = box.addButton("Show in Explorer", QMessageBox.ActionRole)
    box.addButton(QMessageBox.Ok)
    box.exec()
    if box.clickedButton() is reveal:
        show_in_explorer(dest)


def load_runs() -> list[dict]:
    out = []
    for f in sorted(RUNS.glob("*/state.json")) if RUNS.exists() else []:
        try:
            st = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        st["_dir"] = str(f.parent)
        st["_name"] = f.parent.name
        done = "done" in st.get("stages_done", [])
        last = (st.get("stages_done") or [None])[-1]
        st["_status"] = ("Done" if done else "Interrupted" if st.get("stage") == "interrupted"
                         else f"Stopped after {last}" if last else "Not finished")
        if st.get("kind") == "evolve":
            st["_status"] = f"Self-improve: gen {st.get('gen', 0)}, round {st.get('round', 0)}"
        out.append(st)
    out.sort(key=lambda s: s.get("created", ""), reverse=True)
    return out


def find_models() -> list[str]:
    found = []
    for base in (ROOT / "models",):
        if base.exists():
            found += [str(d) for d in sorted(base.iterdir()) if (d / "config.json").exists()]
    return found


# ---------------------------------------------------------------- background tune.py

class TuneProcess(QObject):
    """tune.py as a child with a hidden console. Lines starting '@@' are events; the rest is log."""
    event = Signal(dict)
    line = Signal(str, bool)      # text, transient (a \r progress line)
    finished = Signal(int)

    def __init__(self, args: list[str]):
        super().__init__()
        env = dict(os.environ, MODEL_TUNER_GUI="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   TQDM_MININTERVAL="1")
        self.proc = subprocess.Popen([PY, str(ROOT / "tune.py"), *args], cwd=ROOT, env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     bufsize=0, creationflags=NO_WINDOW)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        buf = b""
        fd = self.proc.stdout.fileno()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf += chunk
            while True:
                m = re.search(rb"[\r\n]", buf)
                if not m:
                    break
                seg, sep, buf = buf[:m.start()], buf[m.start():m.start() + 1], buf[m.end():]
                self._emit(seg.decode("utf-8", "replace"), sep == b"\r")
        if buf:
            self._emit(buf.decode("utf-8", "replace"), False)
        self.finished.emit(self.proc.wait())

    def _emit(self, text: str, transient: bool) -> None:
        text = ANSI.sub("", text)
        if text.startswith("@@"):
            try:
                self.event.emit(json.loads(text[2:]))
                return
            except ValueError:
                pass
        if text.strip():
            self.line.emit(text, transient)

    def send(self, text: str) -> None:
        try:
            self.proc.stdin.write((text + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError:
            pass

    def cancel(self) -> None:
        self.send("@@cancel")

    def running(self) -> bool:
        return self.proc.poll() is None


# ---------------------------------------------------------------- dialogs

class SpecDialog(QDialog):
    """Approve the behavior spec, or add one rule / change the word limit."""

    def __init__(self, spec: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review behavior spec")
        self.resize(720, 640)
        self.answer = ""
        lay = QVBoxLayout(self)
        lay.addWidget(heading("Does this describe what you want?", 15))
        lay.addWidget(muted("The teacher model writes every training answer by these rules, and grades them "
                            "against them. Approve, or add one rule and the examples are rewritten."))

        grid = QGridLayout()
        self.do = QListWidget()
        self.do.addItems(spec.get("do", []))
        self.dont = QListWidget()
        self.dont.addItems(spec.get("dont", []))
        for w in (self.do, self.dont):
            w.setSelectionMode(QAbstractItemView.NoSelection)
            w.setWordWrap(True)
        grid.addWidget(QLabel("<b>Do</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Don't</b>"), 0, 1)
        grid.addWidget(self.do, 1, 0)
        grid.addWidget(self.dont, 1, 1)
        lay.addLayout(grid, 2)

        row = QHBoxLayout()
        row.addWidget(QLabel("Longest allowed answer:"))
        self.limit = QSpinBox()
        self.limit.setRange(5, 4000)
        self.limit.setValue(int(spec.get("max_words", 400)))
        self.limit.setSuffix(" words")
        self.orig_limit = self.limit.value()
        row.addWidget(self.limit)
        row.addStretch()
        lay.addLayout(row)

        lay.addWidget(QLabel("<b>Example answers</b>"))
        ex = QTextBrowser()
        ex.setHtml("".join(
            f"<p><span style='color:gray'>User:</span> {escape(e['prompt'])}<br>"
            f"<span style='color:gray'>Model:</span> {escape(e['response']).replace(chr(10), '<br>')}</p>"
            for e in spec.get("examples", [])))
        lay.addWidget(ex, 2)

        self.rule = QLineEdit()
        self.rule.setPlaceholderText("Add a rule, e.g. \"never use emoji\" (start with \"don't\" for a Don't rule)")
        self.rule.setClearButtonEnabled(True)
        lay.addWidget(self.rule)

        box = QDialogButtonBox()
        self.approve = box.addButton("Approve", QDialogButtonBox.AcceptRole)
        self.apply = box.addButton("Apply and rewrite examples", QDialogButtonBox.ActionRole)
        cancel = box.addButton("Cancel run", QDialogButtonBox.RejectRole)
        self.approve.setDefault(True)
        self.apply.setEnabled(False)
        self.rule.textChanged.connect(self._dirty)
        self.limit.valueChanged.connect(self._dirty)
        self.approve.clicked.connect(self._on_approve)
        self.apply.clicked.connect(self._on_apply)
        cancel.clicked.connect(self.reject)
        lay.addWidget(box)
        self.pending: list[str] = []

    def _dirty(self) -> None:
        changed = bool(self.rule.text().strip()) or self.limit.value() != self.orig_limit
        self.apply.setEnabled(changed)
        self.approve.setEnabled(not changed)
        (self.apply if changed else self.approve).setDefault(True)

    def _on_apply(self) -> None:
        if self.limit.value() != self.orig_limit:
            self.pending.append(f"limit {self.limit.value()}")
        if self.rule.text().strip():
            self.pending.append(self.rule.text().strip())
        self.accept()

    def _on_approve(self) -> None:
        self.pending = [""]
        self.accept()


class SamplesDialog(QDialog):
    def __init__(self, ev: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review training examples")
        self.resize(720, 600)
        lay = QVBoxLayout(self)
        lay.addWidget(heading("Train on examples like these?", 15))
        if ev.get("generated"):
            msg = (f"{ev.get('survived')} of {ev.get('generated')} generated answers passed the filter. "
                   f"Training will use {ev.get('total')}. Here are 5 at random.")
        else:
            msg = f"Training will use {ev.get('total')} examples. Here are 5 at random."
        lay.addWidget(muted(msg))
        view = QTextBrowser()
        view.setHtml("".join(
            f"<p><b>{escape(r['prompt'])}</b><br>{escape(r['response']).replace(chr(10), '<br>')}</p><hr>"
            for r in ev.get("rows", [])))
        lay.addWidget(view, 1)
        box = QDialogButtonBox()
        ok = box.addButton("Start training", QDialogButtonBox.AcceptRole)
        box.addButton("Cancel run", QDialogButtonBox.RejectRole)
        ok.setDefault(True)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)


class CompareDialog(QDialog):
    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Base vs tuned - {path.parent.name}")
        self.resize(900, 760)
        lay = QVBoxLayout(self)
        view = QTextBrowser()
        view.setOpenExternalLinks(True)
        view.setMarkdown(path.read_text("utf-8"))
        lay.addWidget(view)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        open_btn = box.addButton("Open file", QDialogButtonBox.ActionRole)
        open_btn.clicked.connect(lambda: open_path(path))
        box.rejected.connect(self.reject)
        lay.addWidget(box)


class ChatWindow(QDialog):
    """Chat with a tuned GGUF through llama.cpp server (started here, stopped on close)."""
    reply = Signal(str)
    ready = Signal(str)

    def __init__(self, run: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Chat - {run['_name']}")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.resize(720, 680)
        self.run = run
        self.history: list[dict] = []
        self.server = None
        lay = QVBoxLayout(self)
        self.view = QTextBrowser()
        lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("Loading the model...")
        self.input.setEnabled(False)
        self.send_btn = QPushButton("Send")
        self.send_btn.setDefault(True)
        self.send_btn.setEnabled(False)
        clear = QPushButton("Clear")
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        row.addWidget(clear)
        lay.addLayout(row)
        self.status = muted(f"Model: {Path(run.get('gguf', '')).name}")
        lay.addWidget(self.status)
        self.send_btn.clicked.connect(self._send)
        self.input.returnPressed.connect(self._send)
        clear.clicked.connect(self._clear)
        self.reply.connect(self._on_reply)
        self.ready.connect(self._on_ready)
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self) -> None:
        from tuner.serve import ModelServer
        try:
            self.server = ModelServer(self.run["gguf"], float(self.run.get("vram_gb", 12)),
                                      Path(self.run["_dir"]) / "serve.log", backend="llama.cpp",
                                      label=self.run["_name"])
            self.server.start()
            self.ready.emit("")
        except Exception as e:  # noqa: BLE001
            self.ready.emit(str(e))

    def _on_ready(self, err: str) -> None:
        if err:
            self.input.setPlaceholderText("The model could not start")
            self.status.setText(f"Could not start the model: {err}")
            return
        self.input.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.input.setPlaceholderText("Type a message")
        self.input.setFocus()

    def _append(self, who: str, text: str) -> None:
        color = "gray" if who == "You" else accent().name()
        self.view.append(f"<p><b style='color:{color}'>{who}</b><br>{escape(text).replace(chr(10), '<br>')}</p>")
        self.view.moveCursor(QTextCursor.End)

    def _send(self) -> None:
        text = self.input.text().strip()
        if not text or not self.server:
            return
        self.input.clear()
        self._append("You", text)
        self.history.append({"role": "user", "content": text})
        self.input.setEnabled(False)
        self.send_btn.setEnabled(False)
        self.status.setText("Thinking...")
        msgs = list(self.history)
        threading.Thread(target=lambda: self.reply.emit(
            self._safe_chat(msgs)), daemon=True).start()

    def _safe_chat(self, msgs) -> str:
        try:
            return self.server.chat(msgs, max_tokens=1024, temperature=0.7) or ""
        except Exception as e:  # noqa: BLE001
            return f"[error: {e}]"

    def _on_reply(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})
        self._append(self.run["_name"], text)
        self.status.setText(f"Model: {Path(self.run.get('gguf', '')).name}")
        self.input.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.input.setFocus()

    def _clear(self) -> None:
        self.history = []
        self.view.clear()

    def closeEvent(self, e) -> None:
        if self.server:
            threading.Thread(target=self.server.stop, daemon=True).start()
        super().closeEvent(e)

    def reject(self) -> None:
        self.close()


# ---------------------------------------------------------------- pages

class NewTunePage(QWidget):
    start_requested = Signal(list)

    def __init__(self, settings: QSettings):
        super().__init__()
        self.settings = settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 24)
        outer.addWidget(heading("New tune"))
        outer.addWidget(muted("Describe how the model should behave. Model Tuner writes the training data, "
                              "trains, tests and exports a Q4_K_M GGUF."))
        outer.addSpacing(8)

        model_box = QGroupBox("Model")
        mf = QFormLayout(model_box)
        mrow = QHBoxLayout()
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setInsertPolicy(QComboBox.NoInsert)
        self.model.lineEdit().setPlaceholderText("A Hugging Face model folder (safetensors)")
        recent = settings.value("recent_models", [], list) or []
        for m in dict.fromkeys(recent + find_models()):
            self.model.addItem(Path(m).name, m)
        self.model.setCurrentIndex(0 if self.model.count() else -1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_model)
        mrow.addWidget(self.model, 1)
        mrow.addWidget(browse)
        mf.addRow("Base model", mrow)
        self.model_info = muted()
        mf.addRow("", self.model_info)
        outer.addWidget(model_box)

        beh = QGroupBox("Behavior")
        bl = QVBoxLayout(beh)
        self.instruction = QPlainTextEdit()
        self.instruction.setPlaceholderText("e.g. answer in one short sentence, no fluff")
        self.instruction.setFixedHeight(72)
        bl.addWidget(self.instruction)
        chips = QHBoxLayout()
        chips.addWidget(muted("Try:"))
        for ex in EXAMPLES:
            b = QPushButton(ex)
            b.setFlat(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, t=ex: self.instruction.setPlainText(t))
            chips.addWidget(b)
        chips.addStretch()
        bl.addLayout(chips)
        outer.addWidget(beh)

        st = QGroupBox("Strength")
        sl = QVBoxLayout(st)
        srow = QHBoxLayout()
        self.strength = QButtonGroup(self)
        for i, k in enumerate(STRENGTH):
            rb = QRadioButton(k.capitalize())
            rb.setProperty("key", k)
            self.strength.addButton(rb, i)
            srow.addWidget(rb)
            if k == "medium":
                rb.setChecked(True)
        srow.addStretch()
        sl.addLayout(srow)
        self.strength_text = muted(STRENGTH_TEXT["medium"])
        sl.addWidget(self.strength_text)
        self.strength.buttonToggled.connect(
            lambda b, on: on and self.strength_text.setText(STRENGTH_TEXT[b.property("key")]))
        outer.addWidget(st)

        self.adv_toggle = QToolButton()
        self.adv_toggle.setText("Advanced options")
        self.adv_toggle.setCheckable(True)
        self.adv_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.adv_toggle.setArrowType(Qt.RightArrow)
        self.adv_toggle.setAutoRaise(True)
        outer.addWidget(self.adv_toggle)
        self.adv = QGroupBox()
        af = QFormLayout(self.adv)
        self.teacher = self._path_row(af, "Teacher model", "Default: the base model itself. A larger model "
                                      "(folder or .gguf) writes better data, slower.", teacher=True)
        self.examples = self._path_row(af, "Your examples", "Optional .jsonl of prompt/response pairs, "
                                       "used ahead of generated ones.", jsonl=True)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Default: made from the instruction")
        af.addRow("Run name", self.name)
        self.unattended = QCheckBox("Skip both reviews (unattended run)")
        af.addRow("", self.unattended)
        self.adv.setVisible(False)
        self.adv_toggle.toggled.connect(self._toggle_adv)
        outer.addWidget(self.adv)

        outer.addStretch()
        brow = QHBoxLayout()
        brow.addStretch()
        self.start_btn = QPushButton("Start tuning")
        self.start_btn.setDefault(True)
        self.start_btn.setMinimumWidth(140)
        self.start_btn.clicked.connect(self._start)
        brow.addWidget(self.start_btn)
        outer.addLayout(brow)

        self.model.currentIndexChanged.connect(self._model_changed)
        self.model.lineEdit().editingFinished.connect(self._model_changed)
        QTimer.singleShot(0, self._model_changed)

    def _toggle_adv(self, on: bool) -> None:
        self.adv.setVisible(on)
        self.adv_toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)

    def _path_row(self, form: QFormLayout, label: str, hint: str, teacher=False, jsonl=False) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText(hint)
        edit.setClearButtonEnabled(True)
        btn = QPushButton("Browse...")
        if teacher:
            menu = QMenu(btn)
            menu.addAction("Model folder...", lambda: self._pick_dir(edit))
            menu.addAction("GGUF file...", lambda: self._pick_file(edit, "GGUF (*.gguf)"))
            btn.setMenu(menu)
        else:
            btn.clicked.connect(lambda: self._pick_file(edit, "JSON Lines (*.jsonl)"))
        row.addWidget(edit, 1)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _pick_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose a model folder", str(ROOT / "models"))
        if d:
            edit.setText(str(Path(d)))

    def _pick_file(self, edit: QLineEdit, filt: str) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose a file", str(ROOT), filt)
        if f:
            edit.setText(str(Path(f)))

    def _browse_model(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose a Hugging Face model folder", str(ROOT / "models"))
        if d:
            d = str(Path(d))
            idx = self.model.findData(d)
            if idx < 0:
                self.model.insertItem(0, Path(d).name, d)
                idx = 0
            self.model.setCurrentIndex(idx)

    def model_path(self) -> str:
        data = self.model.currentData()
        text = self.model.currentText().strip()
        if data and Path(data).name == text:
            return data
        return text

    def _model_changed(self) -> None:
        p = self.model_path()
        if not p:
            self.model_info.setText("Choose a model folder. GGUF files can't be trained; they can be the teacher.")
            return
        try:
            from tuner.detect import detect
            info = detect(p)
            method = "QLoRA 4-bit" if info["vram_gb"] < 16 or info["params"] > 8e9 else "LoRA bf16"
            self.model_info.setText(f"{info['architecture']}, {info['params_b']:.2f}B parameters. "
                                    f"{info['gpu']} ({info['vram_gb']:.0f} GB): {method}.")
            self.model_info.setStyleSheet("")
        except Exception as e:  # noqa: BLE001
            self.model_info.setText(str(e))
            self.model_info.setStyleSheet("color:#c42b1c")

    def _start(self) -> None:
        model = self.model_path()
        instr = " ".join(self.instruction.toPlainText().split())
        if not model or not (Path(model) / "config.json").exists():
            QMessageBox.warning(self, APP_NAME, "Choose a Hugging Face model folder (one with config.json).")
            return
        if not instr:
            QMessageBox.warning(self, APP_NAME, "Describe how the model should behave.")
            self.instruction.setFocus()
            return
        args = [model, instr, "--strength", self.strength.checkedButton().property("key")]
        if self.teacher.text().strip():
            args += ["--teacher", self.teacher.text().strip()]
        if self.examples.text().strip():
            args += ["--examples", self.examples.text().strip()]
        if self.name.text().strip():
            args += ["--name", self.name.text().strip()]
        if self.unattended.isChecked():
            args.append("--yes")
        recent = [model] + [m for m in (self.settings.value("recent_models", [], list) or []) if m != model]
        self.settings.setValue("recent_models", recent[:8])
        self.start_requested.emit(args)


class ProgressPage(QWidget):
    """Live view of one tune.py job."""
    back = Signal()
    open_chat = Signal(str)

    def __init__(self):
        super().__init__()
        self.job: TuneProcess | None = None
        self.spec: dict | None = None
        self.samples: dict | None = None
        self.pending_answers: list[str] = []
        self.current = None
        self.run_name = None
        self.result: dict | None = None
        self.cancelling = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 24)
        self.title = heading("Tuning")
        self.subtitle = muted()
        outer.addWidget(self.title)
        outer.addWidget(self.subtitle)
        outer.addSpacing(8)

        body = QHBoxLayout()
        self.stages = QListWidget()
        self.stages.setFixedWidth(220)
        self.stages.setSelectionMode(QAbstractItemView.NoSelection)
        self.stages.setFocusPolicy(Qt.NoFocus)
        self.stages.setFrameShape(QFrame.NoFrame)
        self.stages.setIconSize(QSize(20, 20))
        self.stages.setSpacing(4)
        self.stages.setStyleSheet("QListWidget{background:transparent}")
        body.addWidget(self.stages)

        right = QVBoxLayout()
        self.stage_title = heading("", 14)
        right.addWidget(self.stage_title)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        right.addWidget(self.bar)
        self.status = muted()
        self.status.setWordWrap(False)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        right.addWidget(self.status)
        self.facts = QLabel()
        self.facts.setWordWrap(True)
        self.facts.setTextFormat(Qt.RichText)
        right.addWidget(self.facts)

        self.result_box = QGroupBox("Result")
        rl = QVBoxLayout(self.result_box)
        self.result_label = QLabel()
        self.result_label.setTextFormat(Qt.RichText)
        rl.addWidget(self.result_label)
        rb = QHBoxLayout()
        self.btn_compare = QPushButton("View comparison")
        self.btn_explorer = QPushButton("Show GGUF in Explorer")
        self.btn_chat = QPushButton("Chat with it")
        self.btn_lms = QPushButton("Send to LM Studio")
        for b in (self.btn_compare, self.btn_explorer, self.btn_chat, self.btn_lms):
            rb.addWidget(b)
        rb.addStretch()
        rl.addLayout(rb)
        self.btn_compare.clicked.connect(lambda: CompareDialog(Path(self.result["compare"]), self).exec())
        self.btn_explorer.clicked.connect(lambda: show_in_explorer(self.result["gguf"]))
        self.btn_chat.clicked.connect(lambda: self.open_chat.emit(self.result["run"]))
        self.btn_lms.clicked.connect(lambda: send_to_lmstudio(self, self.result["gguf"]))
        self.result_box.setVisible(False)
        right.addWidget(self.result_box)

        self.details_btn = QToolButton()
        self.details_btn.setText("Details")
        self.details_btn.setCheckable(True)
        self.details_btn.setAutoRaise(True)
        self.details_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.details_btn.setArrowType(Qt.RightArrow)
        right.addWidget(self.details_btn)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(QFont("Cascadia Mono", 9) if "Cascadia Mono" in QFontDatabase.families() else QFont("Consolas", 9))
        self.log.setVisible(False)
        right.addWidget(self.log, 1)
        self.details_btn.toggled.connect(self._toggle_log)
        right.addStretch()
        body.addLayout(right, 1)
        outer.addLayout(body, 1)

        brow = QHBoxLayout()
        self.btn_folder = QPushButton("Open run folder")
        self.btn_folder.clicked.connect(lambda: self.run_dir and open_path(self.run_dir))
        brow.addWidget(self.btn_folder)
        brow.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel)
        self.btn_done = QPushButton("New tune")
        self.btn_done.clicked.connect(self.back.emit)
        brow.addWidget(self.btn_cancel)
        brow.addWidget(self.btn_done)
        outer.addLayout(brow)
        self.run_dir = None

    def _toggle_log(self, on: bool) -> None:
        self.log.setVisible(on)
        self.details_btn.setArrowType(Qt.DownArrow if on else Qt.RightArrow)

    # -- job lifecycle
    def busy(self) -> bool:
        return bool(self.job and self.job.running())

    def start(self, args: list[str], title: str, subtitle: str) -> None:
        self.title.setText(title)
        self.subtitle.setText(subtitle)
        self.stages.clear()
        for key, label in STAGES:
            it = QListWidgetItem(dot_icon("pending"), label)
            it.setData(Qt.UserRole, key)
            it.setSizeHint(QSize(200, 32))
            self.stages.addItem(it)
        self.log.clear()
        self.facts.clear()
        self.result_box.setVisible(False)
        self.result = None
        self.current = None
        self.run_dir = None
        self.cancelling = False
        self.pending_answers = []
        self.stage_title.setText("Starting...")
        self.status.setText("")
        self.bar.setRange(0, 0)
        self.bar.setVisible(True)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setVisible(True)
        self.btn_done.setVisible(False)
        self.btn_folder.setEnabled(False)
        self.job = TuneProcess(args)
        self.job.event.connect(self._on_event)
        self.job.line.connect(self._on_line)
        self.job.finished.connect(self._on_finished)

    def _set_stage(self, key: str) -> None:
        idx = STAGE_INDEX.get(key)
        if idx is None:
            return
        for i in range(self.stages.count()):
            it = self.stages.item(i)
            if i < idx:
                it.setIcon(dot_icon("done"))
            elif i == idx:
                it.setIcon(dot_icon("active"))
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            else:
                it.setIcon(dot_icon("pending"))
            if i != idx:
                f = it.font()
                f.setBold(False)
                it.setFont(f)
        self.current = key
        self.stage_title.setText(dict(STAGES)[key])
        self.status.setText("")
        self.bar.setRange(0, 0)

    def _mark_all_done(self) -> None:
        for i in range(self.stages.count()):
            it = self.stages.item(i)
            it.setIcon(dot_icon("done"))
            f = it.font()
            f.setBold(False)
            it.setFont(f)

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "stage":
            self._set_stage(ev["name"])
        elif kind == "run":
            self.run_name = ev["name"]
            self.run_dir = ev["dir"]
            self.btn_folder.setEnabled(True)
            self.title.setText(ev["name"])
            if ev.get("instruction"):
                self.subtitle.setText(f"“{ev['instruction']}”")
            for key in ev.get("done", []):   # resumed run: tick what's already finished
                if key in STAGE_INDEX:
                    self.stages.item(STAGE_INDEX[key]).setIcon(dot_icon("done"))
        elif kind == "plan":
            info = ev["info"]
            self.facts.setText(
                f"<span style='color:gray'>{escape(Path(info['path']).name)}, {info['params_b']:.2f}B, "
                f"{ev['method'].upper()}, {ev['examples']} examples, {ev['epochs']} epoch(s). "
                f"Teacher: {escape(ev['teacher'])} ({ev['backend']}).</span>")
        elif kind == "progress":
            total = max(1, int(ev["total"]))
            self.bar.setRange(0, total)
            self.bar.setValue(int(ev["done"]))
            if ev["stage"] == "train":
                self.status.setText(f"Training: step {ev['done']} of {ev['total']}")
            else:
                label = SUBSTAGE_LABEL.get(ev["stage"], ev["stage"])
                self.status.setText(f"{label}: {ev['done']} of {ev['total']}")
        elif kind == "loss":
            self.status.setText(self.status.text().split("  ·")[0] + f"  ·  loss {ev['loss']:.3f}")
        elif kind == "filtered":
            self.facts.setText(self.facts.text() + f"<br>{ev['survived']} of {ev['generated']} generated "
                               f"answers passed the filter; training on {ev['train_examples']}.")
        elif kind == "spec":
            self.spec = ev["spec"]
        elif kind == "samples":
            self.samples = ev
        elif kind == "ask":
            QTimer.singleShot(0, lambda k=ev.get("kind"): self._ask(k))
        elif kind == "result":
            self.result = ev
            self._mark_all_done()
            before, after = ev.get("pass_before"), ev.get("pass_after")
            self.result_label.setText(
                f"<span style='font-size:22pt;font-weight:600'>{before:.0%} → {after:.0%}</span>"
                f"<br><span style='color:gray'>Pass rate on 10 held-out prompts, before and after, graded by "
                f"the teacher.<br>{escape(ev['gguf'])}</span>")
            self.result_box.setVisible(True)
        elif kind == "interrupted":
            self.stage_title.setText("Stopped")
            self.status.setText("Progress is saved. Resume it from Runs.")
        elif kind == "error":
            self._fail(ev.get("message", "Unknown error"))

    def _fail(self, message: str) -> None:
        if message.startswith("aborted"):
            self.cancelling = True
            self.stage_title.setText("Cancelled")
            self.status.setText("You cancelled this run. Anything finished so far is saved; resume it from Runs.")
            return
        if self.current in STAGE_INDEX:
            self.stages.item(STAGE_INDEX[self.current]).setIcon(dot_icon("failed"))
        self.stage_title.setText("Something went wrong")
        self.status.setText(message)
        self.status.setWordWrap(True)

    def _ask(self, kind: str) -> None:
        if not self.busy():
            return
        if kind == "spec":
            if self.pending_answers:
                self.job.send(self.pending_answers.pop(0))
                return
            dlg = SpecDialog(self.spec or {}, self)
            if dlg.exec() == QDialog.Accepted:
                answers = dlg.pending or [""]
                self.job.send(answers[0])
                self.pending_answers = answers[1:]
                if answers[0]:
                    self.status.setText("Rewriting the examples with your change...")
            elif self._confirm_cancel():
                self.job.send("n")
            else:
                self._ask(kind)
        else:
            dlg = SamplesDialog(self.samples or {}, self)
            if dlg.exec() == QDialog.Accepted:
                self.job.send("")
            elif self._confirm_cancel():
                self.job.send("n")
            else:
                self._ask(kind)

    def _on_line(self, text: str, transient: bool) -> None:
        if not transient:
            self.log.appendPlainText(text)
        clean = text.strip()
        # Unsloth only fires step callbacks now and then; the trainer's own "12/88 [" bar is every step.
        m = TQDM_STEP.search(clean) if self.current == "train" else None
        if m and int(m.group(2)) > 1:
            done, total = int(m.group(1)), int(m.group(2))
            self.bar.setRange(0, total)
            self.bar.setValue(done)
            loss = self.status.text().split("  ·")[1:] if "  ·" in self.status.text() else []
            self.status.setText(f"Training: step {done} of {total}" + ("  ·" + loss[0] if loss else ""))
            return
        if clean and not NOISE.search(clean) \
                and not clean.startswith(("{", "Traceback", "File ", "User:", "Bot:", "=", "Do:", "Don't:", "- ")) \
                and not (self.current in ("data", "train") and self.bar.maximum() > 0):
            self.status.setText(clean[:200])

    def _on_finished(self, rc: int) -> None:
        self.bar.setRange(0, 1)
        self.bar.setValue(1 if rc == 0 else 0)
        self.btn_cancel.setVisible(False)
        self.btn_done.setVisible(True)
        if rc == 0 and self.result:
            self.stage_title.setText("Done")
            self.status.setText("The GGUF is ready and its path was added to ranking-drop.txt.")
        elif rc == 0:
            self.stage_title.setText("Finished")
        elif rc == 130 or self.cancelling:
            if self.stage_title.text() != "Cancelled":
                self.stage_title.setText("Stopped")
                self.status.setText("Progress is saved. Resume it from Runs.")
        elif self.stage_title.text() != "Something went wrong":
            tail = [l for l in self.log.toPlainText().splitlines() if l.strip()][-1:] or [""]
            self._fail(f"tune.py exited with code {rc}. {tail[0][:300]}")
            self.details_btn.setChecked(True)

    def _confirm_cancel(self) -> bool:
        return QMessageBox.question(
            self, APP_NAME, "Stop this run?\n\nEverything finished so far is saved, and you can resume it "
            "from Runs.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def cancel(self, ask: bool = True) -> None:
        if not self.busy() or (ask and not self._confirm_cancel()):
            return
        self.cancelling = True
        self.btn_cancel.setEnabled(False)
        self.stage_title.setText("Stopping...")
        self.status.setText("Saving progress (training saves a checkpoint first)...")
        self.job.cancel()


class RunsPage(QWidget):
    resume = Signal(str, object)   # name, strength or None
    chat = Signal(dict)

    COLS = ["Name", "Instruction", "Base model", "Strength", "Before", "After", "Status", "Created"]

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 24)
        top = QHBoxLayout()
        top.addWidget(heading("Runs"))
        top.addStretch()
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        top.addWidget(refresh)
        outer.addLayout(top)
        outer.addWidget(muted("Every tune you've run. Pass rates are on 10 held-out prompts, graded by the teacher."))
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(True)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.ResizeToContents)
        h.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.table.doubleClicked.connect(lambda _: self._compare_or_folder())
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        outer.addWidget(self.table, 1)

        brow = QHBoxLayout()
        self.b_resume = QPushButton("Resume")
        self.b_retrain = QPushButton("Retrain...")
        self.b_chat = QPushButton("Chat")
        self.b_compare = QPushButton("View comparison")
        self.b_lms = QPushButton("Send to LM Studio")
        self.b_folder = QPushButton("Open folder")
        for b in (self.b_resume, self.b_retrain, self.b_chat, self.b_compare, self.b_lms, self.b_folder):
            brow.addWidget(b)
        brow.addStretch()
        outer.addLayout(brow)
        self.b_resume.clicked.connect(lambda: self._sel() and self.resume.emit(self._sel()["_name"], None))
        self.b_retrain.clicked.connect(self._retrain)
        self.b_chat.clicked.connect(lambda: self._sel() and self.chat.emit(self._sel()))
        self.b_compare.clicked.connect(self._compare)
        self.b_lms.clicked.connect(lambda: self._sel() and send_to_lmstudio(self, self._sel()["gguf"]))
        self.b_folder.clicked.connect(lambda: self._sel() and open_path(self._sel()["_dir"]))
        self.runs: list[dict] = []
        self.refresh()

    def refresh(self) -> None:
        self.runs = load_runs()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.runs))
        pct = lambda v: "" if v is None else f"{v:.0%}"
        for r, st in enumerate(self.runs):
            vals = [st["_name"], st.get("instruction", ""), Path(st.get("base", "")).name,
                    st.get("strength", "").capitalize(), pct(st.get("pass_before")), pct(st.get("pass_after")),
                    st["_status"], st.get("created", "")]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole, r)
                if c in (4, 5):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, it)
        self.table.setSortingEnabled(True)
        self.table.sortItems(7, Qt.DescendingOrder)  # newest first
        self._sel_changed()

    def _sel(self) -> dict | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.runs[self.table.item(rows[0].row(), 0).data(Qt.UserRole)]

    def _sel_changed(self) -> None:
        st = self._sel()
        done = bool(st and st["_status"] == "Done")
        self.b_resume.setEnabled(bool(st) and not done)
        self.b_retrain.setEnabled(bool(st) and "data" in (st or {}).get("stages_done", []))
        self.b_chat.setEnabled(bool(st and st.get("gguf") and Path(st["gguf"]).exists()))
        self.b_lms.setEnabled(self.b_chat.isEnabled())
        self.b_compare.setEnabled(bool(st and (Path(st["_dir"]) / "compare.md").exists()))
        self.b_folder.setEnabled(bool(st))

    def _retrain(self) -> None:
        st = self._sel()
        if not st:
            return
        others = [k.capitalize() for k in STRENGTH if k != st.get("strength")]
        choice, ok = QInputDialog.getItem(self, "Retrain", f"Retrain “{st['_name']}” with the same data "
                                          "at strength:", others, 0, False)
        if ok:
            self.resume.emit(st["_name"], choice.lower())

    def _compare(self) -> None:
        st = self._sel()
        if st:
            CompareDialog(Path(st["_dir"]) / "compare.md", self).exec()

    def _compare_or_folder(self) -> None:
        st = self._sel()
        if st and (Path(st["_dir"]) / "compare.md").exists():
            self._compare()
        elif st:
            open_path(st["_dir"])

    def _menu(self, pos) -> None:
        if not self._sel():
            return
        m = QMenu(self)
        for b in (self.b_resume, self.b_retrain, self.b_chat, self.b_compare, self.b_lms, self.b_folder):
            a = m.addAction(b.text())
            a.setEnabled(b.isEnabled())
            a.triggered.connect(b.click)
        m.exec(self.table.viewport().mapToGlobal(pos))


# ---------------------------------------------------------------- main window

SKILL_NAMES = {"arithmetic": "Arithmetic", "algebra": "Algebra", "word_problems": "Word problems",
               "sequences": "Sequences", "dates": "Dates", "strings": "Letters & words", "code": "Code",
               "format": "Following format rules", "hallucination": "Not making things up", "facts": "Real facts"}
ANGLE_NAMES = {"broad": "Broad", "focus": "Focus", "explore": "Explore", "stretch": "Stretch",
               "consolidate": "Consolidate", "deeper": "Deeper"}
EVOLVE_STAGES = {"hardware": "Measuring this PC", "baseline": "Scoring the original model",
                 "data": "Practicing and checking answers", "train": "Training on verified answers",
                 "export": "Building the challenger", "eval": "Challenger vs champion", "decide": "Deciding"}


class ScoreChart(QWidget):
    """Regression-set score per round: the champion as a step line, each challenger as a dot."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.baseline: float | None = None
        self.history: list[dict] = []

    def set_data(self, baseline, history) -> None:
        self.baseline, self.history = baseline, history or []
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        r = self.rect().adjusted(44, 12, -16, -28)
        text_pen = QPen(pal.color(QPalette.PlaceholderText))
        p.setPen(QPen(pal.color(QPalette.Mid), 1))
        for pct in (0, 25, 50, 75, 100):
            y = r.bottom() - r.height() * pct / 100
            p.drawLine(r.left(), int(y), r.right(), int(y))
            p.setPen(text_pen)
            p.drawText(QRectF(0, y - 8, 38, 16), Qt.AlignRight | Qt.AlignVCenter, f"{pct}%")
            p.setPen(QPen(pal.color(QPalette.Mid), 1))
        if self.baseline is None:
            p.setPen(text_pen)
            p.drawText(r, Qt.AlignCenter, "The score chart appears after the original model is scored.")
            return
        n = len(self.history)
        xs = lambda i: r.left() + (r.width() * (i + 0.5) / (n + 1))  # noqa: E731  (point i: after round i)
        ys = lambda v: r.bottom() - r.height() * v  # noqa: E731
        champ = [self.baseline] + [h["challenger_score"] if h["accept"] else h["champion_score"]
                                   for h in self.history]
        p.setPen(QPen(accent(), 2.5))
        for i in range(n + 1):
            p.drawLine(QPointF(xs(i - 0.5) if i else r.left(), ys(champ[i])),
                       QPointF(xs(i + 0.5) if i < n else r.right(), ys(champ[i])))
            if i:
                p.drawLine(QPointF(xs(i - 0.5), ys(champ[i - 1])), QPointF(xs(i - 0.5), ys(champ[i])))
        p.setPen(Qt.NoPen)
        for i, h in enumerate(self.history, 1):
            p.setBrush(QColor("#0f7b0f") if h["accept"] else pal.color(QPalette.PlaceholderText))
            p.drawEllipse(QPointF(xs(i), ys(h["challenger_score"])), 4.5, 4.5)
        p.setPen(text_pen)
        p.drawText(QRectF(r.left(), r.bottom() + 6, r.width(), 18), Qt.AlignLeft,
                   "Line: current best on the 200-question regression set.  Dots: each challenger "
                   "(green = promoted).")


class ImprovePage(QWidget):
    """Self-improvement on checkable skills: start, watch, stop, continue."""
    busy_changed = Signal(bool)
    open_chat = Signal(dict)

    def __init__(self, settings: QSettings):
        super().__init__()
        self.settings = settings
        self.job: TuneProcess | None = None
        self.run_name: str | None = None
        self.run_dir: str | None = None
        self.state: dict = {}
        self.cancelling = False
        self.stage = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 24)
        outer.addWidget(heading("Self-improve"))
        outer.addWidget(muted(
            "Improves a model in rounds, on skills a computer can check: math, code (run against tests), "
            "logic, following rules, and refusing to make things up. Each round practices its weak spots, "
            "trains only on answers verified correct, and replaces the current best only if it wins on new "
            "questions by a statistically significant margin and got worse at nothing. Runs until you stop it. "
            "The downloaded model is never changed; beaten versions are deleted."))
        outer.addSpacing(6)

        setup = QGroupBox("Model")
        sl = QGridLayout(setup)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setInsertPolicy(QComboBox.NoInsert)
        for m in dict.fromkeys((settings.value("recent_models", [], list) or []) + find_models()):
            self.model.addItem(Path(m).name, m)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        self.btn_start = QPushButton("Start improving")
        self.btn_start.setDefault(True)
        self.btn_start.clicked.connect(self._start)
        sl.addWidget(QLabel("New run from"), 0, 0)
        sl.addWidget(self.model, 0, 1)
        sl.addWidget(browse, 0, 2)
        sl.addWidget(self.btn_start, 0, 3)
        self.existing = QComboBox()
        self.btn_continue = QPushButton("Continue")
        self.btn_continue.clicked.connect(self._continue)
        self.existing.currentIndexChanged.connect(self._show_existing)
        sl.addWidget(QLabel("Or continue"), 1, 0)
        sl.addWidget(self.existing, 1, 1, 1, 2)
        sl.addWidget(self.btn_continue, 1, 3)
        sl.setColumnStretch(1, 1)
        outer.addWidget(setup)

        live = QGroupBox("Now")
        ll = QVBoxLayout(live)
        top = QHBoxLayout()
        self.stage_title = QLabel("Not running")
        f = self.stage_title.font()
        f.setPointSizeF(f.pointSizeF() + 2)
        f.setBold(True)
        self.stage_title.setFont(f)
        top.addWidget(self.stage_title, 1)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.cancel)
        self.btn_stop.setVisible(False)
        top.addWidget(self.btn_stop)
        ll.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setVisible(False)
        ll.addWidget(self.bar)
        self.status = muted()
        self.status.setWordWrap(True)
        ll.addWidget(self.status)
        self.facts = QLabel()
        self.facts.setTextFormat(Qt.RichText)
        self.facts.setWordWrap(True)
        ll.addWidget(self.facts)
        btns = QHBoxLayout()
        self.btn_chat = QPushButton("Chat with the best version")
        self.btn_lms = QPushButton("Send best to LM Studio")
        self.btn_folder = QPushButton("Open run folder")
        for b in (self.btn_chat, self.btn_lms, self.btn_folder):
            b.setEnabled(False)
            btns.addWidget(b)
        btns.addStretch()
        ll.addLayout(btns)
        self.btn_chat.clicked.connect(lambda: self.open_chat.emit(self._run_dict()))
        self.btn_lms.clicked.connect(lambda: send_to_lmstudio(self, self.state.get("gguf", "")))
        self.btn_folder.clicked.connect(lambda: self.run_dir and open_path(self.run_dir))
        outer.addWidget(live)

        self.chart = ScoreChart()
        cb = QGroupBox("Progress")
        QVBoxLayout(cb).addWidget(self.chart)
        outer.addWidget(cb)

        tabs_row = QHBoxLayout()
        sk = QGroupBox("Skills (current best, latest new questions)")
        skl = QVBoxLayout(sk)
        self.skills = QTableWidget(0, 3)
        self.skills.setHorizontalHeaderLabels(["Skill", "Level", "Correct"])
        self._table_style(self.skills)
        self.skills.setMinimumHeight(340)
        self.skills.setMinimumWidth(400)
        skl.addWidget(self.skills)
        tabs_row.addWidget(sk, 1)
        rb = QGroupBox("Rounds")
        rbl = QVBoxLayout(rb)
        self.rounds = QTableWidget(0, 6)
        self.rounds.setHorizontalHeaderLabels(["Round", "Angle", "Challenger", "Best before", "New questions",
                                               "Result"])
        self._table_style(self.rounds)
        rbl.addWidget(self.rounds)
        tabs_row.addWidget(rb, 2)
        outer.addLayout(tabs_row)

        hw = QGroupBox("This PC")
        hwl = QVBoxLayout(hw)
        self.hw = QTableWidget(0, 4)
        self.hw.setHorizontalHeaderLabels(["Quantization", "Size", "Accuracy", "Speed"])
        self._table_style(self.hw)
        self.hw.setMaximumHeight(170)
        hwl.addWidget(self.hw)
        self.hw_note = muted()
        self.hw_note.setWordWrap(True)
        hwl.addWidget(self.hw_note)
        outer.addWidget(hw)

        self.details_btn = QToolButton()
        self.details_btn.setText("Details")
        self.details_btn.setCheckable(True)
        self.details_btn.setAutoRaise(True)
        self.details_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.details_btn.setArrowType(Qt.RightArrow)
        outer.addWidget(self.details_btn)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setMinimumHeight(220)
        self.log.setFont(QFont("Cascadia Mono", 9) if "Cascadia Mono" in QFontDatabase.families() else QFont("Consolas", 9))
        self.log.setVisible(False)
        outer.addWidget(self.log)
        self.details_btn.toggled.connect(lambda on: (self.log.setVisible(on), self.details_btn.setArrowType(
            Qt.DownArrow if on else Qt.RightArrow)))
        outer.addStretch()
        self.refresh_existing()

    @staticmethod
    def _table_style(t: QTableWidget) -> None:
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.NoSelection)
        t.horizontalHeader().setStretchLastSection(True)
        t.setMinimumHeight(150)

    @staticmethod
    def _fit(t: QTableWidget) -> None:
        """Size columns to their text; the windows11 style elides without some extra room."""
        t.resizeColumnsToContents()
        for c in range(t.columnCount() - 1):
            t.setColumnWidth(c, t.columnWidth(c) + 20)

    # -- choosing
    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose a Hugging Face model folder", str(ROOT / "models"))
        if d:
            d = str(Path(d))
            if self.model.findData(d) < 0:
                self.model.insertItem(0, Path(d).name, d)
            self.model.setCurrentIndex(self.model.findData(d))

    def refresh_existing(self, select: str | None = None) -> None:
        cur = select or self.existing.currentData()
        self.existing.blockSignals(True)
        self.existing.clear()
        for st in load_runs():
            if st.get("kind") == "evolve":
                self.existing.addItem(f"{st['_name']}  ({Path(st.get('base', '')).name}, generation "
                                      f"{st.get('gen', 0)})", st["_name"])
        if cur and self.existing.findData(cur) >= 0:
            self.existing.setCurrentIndex(self.existing.findData(cur))
        self.existing.blockSignals(False)
        self.btn_continue.setEnabled(self.existing.count() > 0 and not self.busy())
        if not self.busy():
            self._show_existing()

    def _show_existing(self) -> None:
        name = self.existing.currentData()
        if self.busy() or not name:
            return
        st = next((s for s in load_runs() if s["_name"] == name), None)
        if st:
            self.run_name, self.run_dir = name, st["_dir"]
            hist = []
            hp = Path(st["_dir"]) / "history.jsonl"
            if hp.exists():
                hist = [json.loads(l) for l in hp.read_text("utf-8").splitlines() if l.strip()]
            self._show_state({**st, "history": hist})

    # -- running
    def busy(self) -> bool:
        return bool(self.job and self.job.running())

    def _start(self) -> None:
        data, text = self.model.currentData(), self.model.currentText().strip()
        model = data if data and Path(data).name == text else text
        if not model or not (Path(model) / "config.json").exists():
            QMessageBox.warning(self, APP_NAME, "Choose a Hugging Face model folder (one with config.json). "
                                "GGUF files can't be trained.")
            return
        if QMessageBox.question(
                self, APP_NAME, f"Start improving {Path(model).name}?\n\nIt first measures this PC (about "
                "10–40 minutes), then runs rounds of about 30 minutes to a few hours each until you press Stop. "
                "It needs free disk space of roughly 2.5× the model's size.") != QMessageBox.Yes:
            return
        self._launch(["evolve", model], f"Starting with {Path(model).name}...")

    def _continue(self, name: str | None = None) -> None:
        name = name or self.existing.currentData()
        if name:
            self._launch(["evolve", "--resume", name], f"Continuing {name}...")

    def _launch(self, args: list[str], title: str) -> None:
        if self.window().progress.busy() or self.busy():
            QMessageBox.information(self, APP_NAME, "Another run is using the GPU. Stop it first.")
            return
        self.log.clear()
        self.hw.setRowCount(0)
        self.cancelling = False
        self.stage = None
        self.stage_title.setText(title)
        self.status.setText("")
        self.bar.setRange(0, 0)
        self.bar.setVisible(True)
        self.btn_stop.setVisible(True)
        self.btn_stop.setEnabled(True)
        self.btn_start.setEnabled(False)
        self.btn_continue.setEnabled(False)
        self.job = TuneProcess(args)
        self.job.event.connect(self._on_event)
        self.job.line.connect(self._on_line)
        self.job.finished.connect(self._on_finished)
        self.busy_changed.emit(True)

    def cancel(self, ask: bool = True) -> None:
        if not self.busy():
            return
        if ask and QMessageBox.question(
                self, APP_NAME, "Stop improving?\n\nThe best version so far is kept. A round in progress is "
                "saved and continues where it left off when you press Continue.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.cancelling = True
        self.btn_stop.setEnabled(False)
        self.stage_title.setText("Stopping...")
        self.status.setText("Saving progress (training saves a checkpoint first)...")
        self.job.cancel()

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "run":
            self.run_name, self.run_dir = ev["name"], ev["dir"]
            self.btn_folder.setEnabled(True)
            self.refresh_existing(select=ev["name"])
        elif kind == "evolve_state":
            self._show_state(ev)
        elif kind == "evolve_stage":
            self.stage = ev["name"]
            self.stage_title.setText(EVOLVE_STAGES.get(ev["name"], ev["name"]) +
                                     (f" · round {self.state.get('round')}" if ev["name"] in
                                      ("data", "train", "export", "eval", "decide") else ""))
            self.status.setText(ev.get("detail", "").capitalize())
            self.bar.setRange(0, 0)
        elif kind == "evolve_round":
            self.state["round"] = ev["round"]
            if ev.get("angle"):
                self.state["angle"] = ev["angle"]
                self._show_state({})
        elif kind == "progress":
            if ev.get("total"):
                self.bar.setRange(0, ev["total"])
                self.bar.setValue(ev["done"])
                label = ev.get("label") or ""
                tps = f" · {ev['tps']:.0f} tokens/s" if ev.get("tps") else ""
                if ev.get("stage") == "train":
                    label = "Training: step"
                self.status.setText(f"{label.capitalize()}: {ev['done']} of {ev['total']}{tps}")
        elif kind == "hardware_row":
            r = self.hw.rowCount()
            self.hw.insertRow(r)
            for c, v in enumerate([ev["quant"], f"{ev['size_gb']:.1f} GB", f"{ev['accuracy']:.0%}",
                                   f"{ev['tokens_per_s']:.0f} tokens/s"]):
                self.hw.setItem(r, c, QTableWidgetItem(v))
            self._fit(self.hw)
        elif kind == "evolve_result":
            verdict = "promoted" if ev["accept"] else "kept the previous best"
            self.log.appendPlainText(f"Round {ev['round']}: {verdict}")
        elif kind == "error":
            self.stage_title.setText("Something went wrong")
            self.status.setText(ev.get("message", ""))
            self.details_btn.setChecked(True)
        elif kind == "interrupted":
            self.stage_title.setText("Stopped")
            self.status.setText("The best version so far is kept. Press Continue to pick up where it stopped.")

    def _on_line(self, text: str, transient: bool) -> None:
        if not transient:
            self.log.appendPlainText(text)
        m = TQDM_STEP.search(text.strip()) if self.stage == "train" else None
        if m and int(m.group(2)) > 1:
            self.bar.setRange(0, int(m.group(2)))
            self.bar.setValue(int(m.group(1)))
            self.status.setText(f"Training: step {m.group(1)} of {m.group(2)}")

    def _on_finished(self, rc: int) -> None:
        self.bar.setVisible(False)
        self.btn_stop.setVisible(False)
        self.btn_start.setEnabled(True)
        if rc not in (0, 130) and not self.cancelling and self.stage_title.text() != "Something went wrong":
            tail = [l for l in self.log.toPlainText().splitlines() if l.strip()][-1:] or [""]
            self.stage_title.setText("Something went wrong")
            self.status.setText(f"Exited with code {rc}. {tail[0][:300]}")
            self.details_btn.setChecked(True)
        elif self.cancelling and self.stage_title.text() == "Stopping...":
            self.stage_title.setText("Stopped")
            self.status.setText("The best version so far is kept. Press Continue to pick up where it stopped.")
        self.job = None
        self.busy_changed.emit(False)
        self.refresh_existing(select=self.run_name)

    # -- display
    def _run_dict(self) -> dict:
        return {"_name": self.run_name, "_dir": self.run_dir, **self.state}

    def _show_state(self, st: dict) -> None:
        self.state.update({k: v for k, v in st.items() if v is not None})
        s = self.state
        gguf = s.get("gguf") or (str(Path(self.run_dir) / f"{self.run_name}-best-{s['quant']}.gguf")
                                 if s.get("quant") and self.run_dir else "")
        if gguf:
            s["gguf"] = gguf
        has = bool(gguf and Path(gguf).exists())
        self.btn_chat.setEnabled(has)
        self.btn_lms.setEnabled(has)
        self.btn_folder.setEnabled(bool(self.run_dir))
        hist = s.get("history") or []
        promoted = sum(1 for h in hist if h.get("accept"))
        parts = []
        if s.get("baseline") is not None:
            parts.append(f"<b>Best version: generation {s.get('gen', 0)}</b> · regression score "
                         f"<b>{s.get('score', 0):.1%}</b> (original: {s['baseline']:.1%})")
        parts.append(f"Rounds finished: {len(hist)} · promoted: {promoted}")
        if s.get("quant"):
            parts.append(f"Running as {s['quant']} with {s.get('parallel')} parallel slots · learning rate "
                         f"{s.get('lr', 0):.1e} · {s.get('examples')} practice questions per round")
        angle = s.get("angle") or "broad"
        stats = s.get("angle_stats") or {}
        tried = ", ".join(f"{ANGLE_NAMES.get(a, a)} {v.get('wins', 0)}/{v.get('tries', 0)}" for a, v in stats.items())
        parts.append(f"Current angle: <b>{ANGLE_NAMES.get(angle, angle)}</b> · rounds lost with it in a row: "
                     f"{s.get('angle_rejects') or 0} of 3 before switching"
                     + (f"<br>Promotions by angle: {tried}" if tried else ""))
        self.facts.setText("<br>".join(parts))
        self.chart.set_data(s.get("baseline"), hist)

        levels, acc = s.get("levels") or {}, s.get("skill_acc") or {}
        self.skills.setRowCount(len(SKILL_NAMES))
        for r, (k, label) in enumerate(SKILL_NAMES.items()):
            for c, v in enumerate([label, str(levels.get(k, "")), f"{acc[k]:.0%}" if k in acc else ""]):
                self.skills.setItem(r, c, QTableWidgetItem(v))

        self._fit(self.skills)
        self.rounds.setRowCount(len(hist))
        for r, h in enumerate(reversed(hist)):
            res = "Promoted" if h["accept"] else "Kept best: " + "; ".join(h.get("reasons", []))
            vals = [str(h["round"]), ANGLE_NAMES.get(h.get("angle", "broad"), ""), f"{h['challenger_score']:.1%}", f"{h['champion_score']:.1%}",
                    f"+{h['wins']} / −{h['losses']} (" + ("p < 0.001" if h['p_better'] < 0.001 else f"p = {h['p_better']:.3f}") + ")", res]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c == 5:
                    it.setToolTip(res)
                self.rounds.setItem(r, c, it)
        self._fit(self.rounds)

        hw = s.get("hardware") or {}
        if hw.get("table") and not self.busy() or (hw.get("table") and self.hw.rowCount() == 0):
            self.hw.setRowCount(0)
            for row in hw["table"]:
                r = self.hw.rowCount()
                self.hw.insertRow(r)
                for c, v in enumerate([row["quant"], f"{row['size_gb']:.1f} GB", f"{row['accuracy']:.0%}",
                                       f"{row['tokens_per_s']:.0f} tokens/s"]):
                    self.hw.setItem(r, c, QTableWidgetItem(v))
        self._fit(self.hw)
        if hw.get("quant"):
            slots = ", ".join(f"{x['parallel']}: {x['tokens_per_s']:.0f}" for x in hw.get("slots", []))
            self.hw_note.setText(f"Chosen: {hw['quant']}, the fastest quantization within one standard error "
                                 f"({hw.get('standard_error', 0):.0%}) of the most accurate. Parallel slots "
                                 f"(tokens/s): {slots}. Chosen: {hw.get('parallel')}.")
        elif not hw:
            self.hw_note.setText("Measured when a run starts.")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("SXStudio", "ModelTuner")
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(960, 680)
        if ICON.exists():
            self.setWindowIcon(QIcon(str(ICON)))

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setFixedWidth(200)
        self.nav.setFrameShape(QFrame.NoFrame)
        self.nav.setIconSize(QSize(18, 18))
        self.nav.setSpacing(3)
        self.nav.setContentsMargins(6, 12, 6, 12)
        style = self.style()
        for text, icon in (("New tune", style.standardIcon(style.StandardPixmap.SP_FileDialogNewFolder)),
                           ("Runs", style.standardIcon(style.StandardPixmap.SP_FileDialogDetailedView)),
                           ("Self-improve", style.standardIcon(style.StandardPixmap.SP_BrowserReload))):
            it = QListWidgetItem(icon, text)
            it.setSizeHint(QSize(180, 36))
            self.nav.addItem(it)
        lay.addWidget(self.nav)

        self.stack = QStackedWidget()
        self.new_page = NewTunePage(self.settings)
        self.progress = ProgressPage()
        self.runs_page = RunsPage()
        self.tune_stack = QStackedWidget()
        self.tune_stack.addWidget(self._scroll(self.new_page))
        self.tune_stack.addWidget(self.progress)
        self.stack.addWidget(self.tune_stack)
        self.stack.addWidget(self.runs_page)
        self.improve_page = ImprovePage(self.settings)
        self.stack.addWidget(self._scroll(self.improve_page))
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.nav.currentRowChanged.connect(self._nav)
        self.nav.setCurrentRow(0)
        self.new_page.start_requested.connect(self._start_new)
        self.runs_page.resume.connect(self._resume)
        self.runs_page.chat.connect(self._chat)
        self.progress.back.connect(self._back_to_form)
        self.progress.open_chat.connect(self._chat_by_name)
        self.improve_page.open_chat.connect(self._chat)
        self.statusBar().showMessage(f"Runs are saved in {RUNS}")
        self._chats: list[ChatWindow] = []

        geo = self.settings.value("geometry")
        if geo:
            self.restoreGeometry(geo)
        else:
            self.resize(1100, 760)

    def _scroll(self, w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.NoFrame)
        return sa

    def _nav(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        if row == 1:
            self.runs_page.refresh()
        if row == 2:
            self.improve_page.refresh_existing()

    def _can_start(self) -> bool:
        if self.improve_page.busy():
            QMessageBox.information(self, APP_NAME, "Self-improve is using the GPU. Stop it first.")
            self.nav.setCurrentRow(2)
            return False
        if self.progress.busy():
            QMessageBox.information(self, APP_NAME, "A run is already going. Only one can use the GPU at a time.")
            self.nav.setCurrentRow(0)
            self.tune_stack.setCurrentIndex(1)
            return False
        return True

    def _start_new(self, args: list[str]) -> None:
        if not self._can_start():
            return
        instr = args[1]
        self.progress.start(args, "Starting...", f"“{instr}”")
        self.tune_stack.setCurrentIndex(1)

    def _resume(self, name: str, strength) -> None:
        st = next((s for s in load_runs() if s["_name"] == name), {})
        if st.get("kind") == "evolve":
            self.nav.setCurrentRow(2)
            self.improve_page.refresh_existing(select=name)
            self.improve_page._continue(name)
            return
        if not self._can_start():
            return
        args = ["retry", name] + (["--strength", strength] if strength else [])
        self.progress.start(args, name, "Resuming..." if not strength else f"Retraining at {strength}...")
        self.nav.setCurrentRow(0)
        self.tune_stack.setCurrentIndex(1)

    def _back_to_form(self) -> None:
        self.tune_stack.setCurrentIndex(0)

    def _chat_by_name(self, name: str) -> None:
        for st in load_runs():
            if st["_name"] == name:
                self._chat(st)
                return

    def _chat(self, st: dict) -> None:
        if (self.progress.busy() or self.improve_page.busy()) and QMessageBox.question(
                self, APP_NAME, "A run is using the GPU. Chatting now will slow it down and may run out of "
                "VRAM. Chat anyway?") != QMessageBox.Yes:
            return
        w = ChatWindow(st, self)
        w.setAttribute(Qt.WA_DeleteOnClose)
        w.show()
        self._chats.append(w)

    def closeEvent(self, e) -> None:
        if self.improve_page.busy():
            r = QMessageBox.question(self, APP_NAME, "Self-improve is running. Stop it and quit?\n\nThe best "
                                     "version is kept and you can continue later.",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.improve_page.cancel(ask=False)
            self.statusBar().showMessage("Stopping and saving progress...")
            try:
                self.improve_page.job.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.improve_page.job.proc.kill()
        if self.progress.busy():
            r = QMessageBox.question(self, APP_NAME, "A run is still going. Stop it and quit?\n\nEverything "
                                     "finished so far is saved, and you can resume it from Runs.",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.progress.cancel(ask=False)
            self.statusBar().showMessage("Stopping the run and saving progress...")
            try:
                self.progress.job.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.progress.job.proc.kill()
        for w in list(self._chats):
            try:
                w.close()
            except RuntimeError:
                pass
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)


def main() -> int:
    if os.name == "nt":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)  # own taskbar icon/group
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("SXStudio")
    if "windows11" in [s.lower() for s in __import__("PySide6.QtWidgets", fromlist=["QStyleFactory"])
                       .QStyleFactory.keys()]:
        app.setStyle("windows11")
    if ICON.exists():
        app.setWindowIcon(QIcon(str(ICON)))
    w = MainWindow()
    w.show()
    # pythonw gui.pyw --improve <model folder>: open on Self-improve and start a run right away.
    if "--improve" in sys.argv[1:-1]:
        model = sys.argv[sys.argv.index("--improve") + 1]
        w.nav.setCurrentRow(2)
        QTimer.singleShot(300, lambda: w.improve_page._launch(["evolve", model], f"Starting with {Path(model).name}..."))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
