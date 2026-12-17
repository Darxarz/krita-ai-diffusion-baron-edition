"""Reads Clip Studio Paint .clip files into Studio documents (all layers, folders, opacity)."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from PyQt6.QtGui import QImage

import krita


@dataclass
class ClipLayer:
    main_id: int
    name: str
    kind: str  # paintlayer, grouplayer
    visible: bool
    opacity: int  # 0..255
    left: int = 0
    top: int = 0
    image: QImage | None = None
    children: list[ClipLayer] = field(default_factory=list)


@dataclass
class ClipDocument:
    path: Path
    width: int
    height: int
    resolution: float
    layers: list[ClipLayer]  # bottom to top
    mtime: float


def _qimage(data: bytes, w: int, h: int, channel_order: str) -> QImage:
    fmt = QImage.Format.Format_RGBA8888 if channel_order == "rgba" else QImage.Format.Format_ARGB32
    img = QImage(data, w, h, w * 4, fmt).copy()
    return img.convertToFormat(QImage.Format.Format_ARGB32)


channel_order = "bgra"  # clipparse returns BGRA, like Krita (checked against a real file)


def read_clip(path: Path) -> ClipDocument:
    import clipparse

    cf = clipparse.ClipFile()
    if not cf.load(str(path)):
        raise ValueError(f"Could not read {path.name}: {cf.error}")
    infos = cf.layers

    def build(index: int) -> ClipLayer | None:
        info = infos[index]
        if info.is_filter:
            return None  # adjustment layers have no pixels; CSP applies them on its side
        layer = ClipLayer(
            main_id=info.main_id,
            name=info.name or "Layer",
            kind="grouplayer" if info.is_group else "paintlayer",
            visible=bool(info.visible),
            opacity=int(info.opacity),
            left=info.left,
            top=info.top,
        )
        if info.is_group:
            layer.children = [c for c in (build(i) for i in cf.children(index)) if c]
        elif info.width > 0 and info.height > 0:
            data = cf.layer_image(index, "masked")
            if data and len(data) == info.width * info.height * 4:
                layer.image = _qimage(data, info.width, info.height, channel_order)
        return layer

    layers = [layer for layer in (build(i) for i in cf.roots) if layer]
    return ClipDocument(
        path=path,
        width=cf.width,
        height=cf.height,
        resolution=float(cf.resolution or 300),
        layers=layers,
        mtime=path.stat().st_mtime,
    )


def to_document(clip: ClipDocument) -> krita.Document:
    doc = krita.Document(clip.width, clip.height, clip.path.stem)
    doc.setResolution(clip.resolution)
    doc.setFileName(str(clip.path))
    doc.source = str(clip.path)
    sync_document(doc, clip)
    doc.setActiveNode(doc._top_layer())
    doc.setModified(False)
    return doc


def sync_document(doc: krita.Document, clip: ClipDocument):
    """Brings the Studio document up to date with the .clip file, keeping layer identity.

    Layers that came from Clip Studio are updated in place (so references and regions that
    point at them keep working). Layers made in the Studio (results, control layers) stay.
    """
    if (doc.width(), doc.height()) != (clip.width, clip.height):
        doc.resizeImage(0, 0, clip.width, clip.height)
    existing = {
        n.external_id: n for n in krita._traverse(doc.rootNode()) if getattr(n, "external_id", "")
    }
    seen: set[str] = set()

    def apply(parent: krita.Node, layers: list[ClipLayer]):
        previous: krita.Node | None = None
        for layer in layers:
            key = f"clip:{layer.main_id}"
            seen.add(key)
            node = existing.get(key)
            if node is None or node.type() != layer.kind:
                node = doc.createNode(layer.name, layer.kind)
                node.external_id = key
                parent.addChildNode(node, previous)
                if previous is None and parent._children[0] is not node:
                    parent._children.remove(node)
                    parent._children.insert(0, node)
            elif node.parentNode() is not parent:
                old = node.parentNode()
                if old is not None:
                    old._children.remove(node)
                parent.addChildNode(node, previous)
            node._name = layer.name
            node._visible = layer.visible
            node._opacity = layer.opacity
            if layer.kind == "paintlayer":
                if layer.image is not None:
                    node._image = layer.image
                    node._origin = krita.QPoint(layer.left, layer.top)
                else:
                    node._image = None
            else:
                apply(node, layer.children)
            _place_after(parent, node, previous)
            previous = node

    apply(doc.rootNode(), clip.layers)
    for key, node in existing.items():
        if key not in seen and node.parentNode() is not None:
            node.parentNode()._children.remove(node)
            node._parent = None
    doc._structure_changed()
    doc._pixels_changed()


def _place_after(parent: krita.Node, node: krita.Node, previous: krita.Node | None):
    """Keeps Clip Studio's order for its layers; Studio-made layers stay above their neighbour."""
    children = parent._children
    children.remove(node)
    if previous is None:
        # first Clip Studio layer: below everything except Studio layers placed at the bottom
        index = 0
    else:
        index = children.index(previous) + 1
        while index < len(children) and not getattr(children[index], "external_id", ""):
            index += 1  # keep Studio layers that sit directly above the previous layer
    children.insert(index, node)


# ---------------------------------------------------------------------------
# Finding the document that is open in Clip Studio
# ---------------------------------------------------------------------------


def recent_clip_files() -> list[Path]:
    """Files from Clip Studio's "recent files" list, most recent first."""
    base = Path(os.environ.get("APPDATA", "")) / "CELSYSUserData" / "CELSYS"
    result: list[Path] = []
    for db in sorted(base.glob("CLIPStudioPaintVer*/RecentFiles/recentfiles"), reverse=True):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            row = con.execute("select * from recentfilescanvas limit 1").fetchone()
            cols = [c[1] for c in con.execute("pragma table_info(recentfilescanvas)")]
            con.close()
        except sqlite3.Error:
            continue
        if not row:
            continue
        values = dict(zip(cols, row, strict=False))
        for i in range(int(values.get("recentfilescanvascount") or 0)):
            path = _decode_path(values.get(f"recentfilescanvasfilebookmark{i}")) or _decode_path(
                values.get(f"recentfilescanvasfilepath{i}")
            )
            if path and path not in result:
                result.append(path)
    return result


def _decode_path(value) -> Path | None:
    if value is None:
        return None
    if isinstance(value, bytes | bytearray | memoryview):
        raw = bytes(value).lstrip(b"\x01").split(b"\x00")[0]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    else:
        text = str(value)
        if "�" in text:
            return None
    path = Path(text)
    return path if path.suffix.lower() == ".clip" else None


def clip_studio_window_title() -> str:
    """Title of Clip Studio's main window: it names the open canvas."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    titles: list[str] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = kernel32.OpenProcess(0x1000, False, pid.value)
        if handle:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size))
            kernel32.CloseHandle(handle)
            if ok and buf.value.lower().endswith("clipstudiopaint.exe"):
                length = user32.GetWindowTextLengthW(hwnd)
                text = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, text, length + 1)
                if text.value:
                    titles.append(text.value)
        return True

    user32.EnumWindows(callback, 0)
    return max(titles, key=len) if titles else ""


def guess_open_clip_file() -> Path | None:
    title = clip_studio_window_title()
    for path in recent_clip_files():
        if path.exists() and (path.name in title or path.stem in title):
            return path
    return None
