"""Moves layers between Baron Studio and Clip Studio Paint.

Clip Studio has no API for other programs. What works without its paid plugin SDK:
  * read: every layer of the saved .clip file (names, folders, visibility, opacity, pixels);
    the Studio watches the file and updates itself each time it is saved (Ctrl+S);
  * write: a layer is put on the clipboard at canvas size and pasted into Clip Studio,
    which creates a new layer at the same position.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from pathlib import Path

from PyQt6.QtCore import QBuffer, QByteArray, QFileSystemWatcher, QIODevice, QMimeData, QObject, QTimer
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

import krita
from ai_diffusion.localization import translate as _
from studio import clip_io


class ClipStudioBridge(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.app = krita.Krita.instance()
        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._file_changed)
        self._reload = QTimer(self)
        self._reload.setSingleShot(True)
        self._reload.setInterval(800)
        self._reload.timeout.connect(self._reload_changed)
        self._pending: set[str] = set()
        self._docs: dict[str, krita.Document] = {}  # .clip path -> Studio document
        self._mtimes: dict[str, float] = {}

    # reading

    def take_canvas(self):
        path = clip_io.guess_open_clip_file()
        if path is None:
            start = str(next(iter(clip_io.recent_clip_files()), Path.home()))
            name, _filter = QFileDialog.getOpenFileName(
                self.window, _("Clip Studio canvas"), start, "Clip Studio (*.clip)"
            )
            if not name:
                return
            path = Path(name)
        self.open_clip(path)

    def open_clip(self, path: Path):
        key = str(path.resolve())
        try:
            clip = clip_io.read_clip(path)
        except Exception as e:
            QMessageBox.warning(self.window, "Baron Studio", f"{_('Could not read the canvas')}: {e}")
            return
        doc = self._docs.get(key)
        if doc is not None and doc in self.app.documents():
            clip_io.sync_document(doc, clip)
            self.app.setActiveDocument(doc)
        else:
            doc = clip_io.to_document(clip)
            self._docs[key] = doc
            self.window.show_document(doc)
        self._mtimes[key] = clip.mtime
        if key not in self._watcher.files():
            self._watcher.addPath(key)
        self.window.statusBar().showMessage(
            _("Canvas taken from Clip Studio. It updates every time you save it there (Ctrl+S)."),
            8000,
        )

    def _file_changed(self, path: str):
        self._pending.add(path)
        self._reload.start()  # wait until Clip Studio has finished writing

    def _reload_changed(self):
        for key in list(self._pending):
            self._pending.discard(key)
            path = Path(key)
            if key not in self._watcher.files() and path.exists():
                self._watcher.addPath(key)  # some programs replace the file when saving
            doc = self._docs.get(key)
            if doc is None or doc not in self.app.documents() or not path.exists():
                continue
            if path.stat().st_mtime == self._mtimes.get(key):
                continue
            try:
                clip = clip_io.read_clip(path)
            except Exception:
                self._pending.add(key)  # still being written, try again
                self._reload.start()
                continue
            self._drop_sent_layers(doc)
            clip_io.sync_document(doc, clip)
            self._mtimes[key] = clip.mtime
            self.window.statusBar().showMessage(_("Updated from Clip Studio"), 4000)

    def _drop_sent_layers(self, doc: krita.Document):
        # A layer that was pasted into Clip Studio comes back with the saved file.
        for node in list(krita._traverse(doc.rootNode())):
            if getattr(node, "sent_to_clip_studio", False):
                node.remove()

    # writing

    def send_result(self):
        doc = self.app.activeDocument()
        node = doc.activeNode() if doc else None
        if doc is None or node is None:
            return
        if getattr(node, "external_id", ""):
            answer = QMessageBox.question(
                self.window,
                "Baron Studio",
                _(
                    "This layer came from Clip Studio. Paste a copy of it into Clip Studio as a new layer?"
                ),
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        image = render_layer(doc, node)
        copy_image(image)
        pasted = paste_into_clip_studio()
        node.sent_to_clip_studio = not getattr(node, "external_id", "")
        message = (
            _("Pasted into Clip Studio as a new layer.")
            if pasted
            else _("The layer is on the clipboard: press Ctrl+V in Clip Studio.")
        )
        self.window.statusBar().showMessage(message, 8000)

    def show_help(self):
        QMessageBox.information(
            self.window,
            "Baron Studio — Clip Studio Paint",
            _(
                "1. Save your canvas in Clip Studio (Ctrl+S) and press F5 here: Baron Studio reads every layer, folder, visibility and opacity.\n"
                "2. Each time you save in Clip Studio, the canvas here updates by itself. Layers made here (results, references) stay.\n"
                "3. Use any layer as a reference, region or control layer, select an area with the selection tools and generate as usual.\n"
                "4. Press F6 to send the active layer: it is pasted into Clip Studio as a new layer at the same position.\n\n"
                "Clip Studio does not let other programs see unsaved changes or its selection, so save before taking the canvas and make the selection here."
            ),
        )


def render_layer(doc: krita.Document, node: krita.Node) -> QImage:
    w, h = doc.width(), doc.height()
    data = node.projectionPixelData(0, 0, w, h)
    return QImage(data.data(), w, h, w * 4, QImage.Format.Format_ARGB32).copy()


def copy_image(image: QImage):
    """Clipboard with PNG (keeps transparency) and a DIB for programs that only read bitmaps."""
    mime = QMimeData()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    mime.setData("PNG", QByteArray(buffer.data()))
    mime.setData("image/png", QByteArray(buffer.data()))
    mime.setImageData(image)
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    clipboard.setMimeData(mime)


def _flatten_on(image: QImage, color) -> QImage:
    out = QImage(image.size(), QImage.Format.Format_ARGB32)
    out.fill(color)
    p = QPainter(out)
    p.drawImage(0, 0, image)
    p.end()
    return out


# ---------------------------------------------------------------------------
# Windows: bring Clip Studio to the front and press Ctrl+V there
# ---------------------------------------------------------------------------

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32


def _clip_studio_window() -> int:
    found: list[tuple[int, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _):
        if not _user32.IsWindowVisible(hwnd) or _user32.GetWindow(hwnd, 4):  # skip owned windows
            return True
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = _kernel32.OpenProcess(0x1000, False, pid.value)
        if handle:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            ok = _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size))
            _kernel32.CloseHandle(handle)
            if ok and buf.value.lower().endswith("clipstudiopaint.exe"):
                rect = wintypes.RECT()
                _user32.GetWindowRect(hwnd, ctypes.byref(rect))
                found.append(((rect.right - rect.left) * (rect.bottom - rect.top), hwnd))
        return True

    _user32.EnumWindows(callback, 0)
    return max(found)[1] if found else 0


def paste_into_clip_studio() -> bool:
    hwnd = _clip_studio_window()
    if not hwnd:
        return False
    if _user32.IsIconic(hwnd):
        _user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    foreground = _user32.GetForegroundWindow()
    this_thread = _kernel32.GetCurrentThreadId()
    other = _user32.GetWindowThreadProcessId(foreground, None)
    _user32.AttachThreadInput(this_thread, other, True)
    _user32.SetForegroundWindow(hwnd)
    _user32.AttachThreadInput(this_thread, other, False)
    deadline = time.monotonic() + 2
    while _user32.GetForegroundWindow() != hwnd and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    if _user32.GetForegroundWindow() != hwnd:
        return False
    time.sleep(0.15)
    _send_ctrl_v()
    return True


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("pad", ctypes.c_byte * 32)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


def _send_ctrl_v():
    send_shortcut(0x56)


def send_shortcut(vk: int, ctrl=True):
    """Presses Ctrl+key with real scan codes: Clip Studio ignores key events without them."""
    keys = ([(0x11, 0)] if ctrl else []) + [(vk, 0), (vk, 2)] + ([(0x11, 2)] if ctrl else [])
    inputs = (_INPUT * len(keys))()
    for item, (code, flags) in zip(inputs, keys, strict=True):
        item.type = 1
        scan = _user32.MapVirtualKeyW(code, 0)
        item.ki = _KEYBDINPUT(code, scan, flags, 0, 0)
    _user32.SendInput(len(keys), inputs, ctypes.sizeof(_INPUT))
