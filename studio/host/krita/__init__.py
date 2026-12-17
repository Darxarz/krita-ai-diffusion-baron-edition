"""Baron Studio host: the part of Krita's Python API that the Baron plugin uses.

The plugin runs unchanged on top of this module. Documents, layers and the selection live in
memory here; the Studio window shows them and the Clip Studio bridge fills and reads them.
Pixel data uses Krita's packed format: 8-bit BGRA (QImage.Format_ARGB32), not premultiplied.
"""

from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtCore import QByteArray, QObject, QPoint, QRect, Qt, QTimer, QUuid, pyqtSignal
from PyQt6.QtGui import QAction, QIcon, QImage, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QDockWidget,
    QDoubleSpinBox,
    QHBoxLayout,
    QSlider,
    QSpinBox,
    QStyle,
    QWidget,
)

IS_MOCK = False
IS_BARON_STUDIO = True

_argb = QImage.Format.Format_ARGB32


def _empty(w: int, h: int) -> QImage:
    img = QImage(max(w, 1), max(h, 1), _argb)
    img.fill(0)
    return img


def _to_bytes(img: QImage) -> QByteArray:
    if img.format() != _argb:
        img = img.convertToFormat(_argb)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    assert ptr is not None
    ptr.setsize(img.sizeInBytes())
    raw = bytes(ptr)
    stride = img.bytesPerLine()
    if stride == w * 4:
        return QByteArray(raw)
    return QByteArray(b"".join(raw[y * stride : y * stride + w * 4] for y in range(h)))


def _from_bytes(data: QByteArray | bytes, w: int, h: int) -> QImage:
    raw = data.data() if isinstance(data, QByteArray) else bytes(data)
    return QImage(raw, w, h, w * 4, _argb).copy()


# ---------------------------------------------------------------------------
# Actions, notifier, windows
# ---------------------------------------------------------------------------


class Action(QAction):
    pass


class Notifier(QObject):
    applicationClosing = pyqtSignal()
    imageCreated = pyqtSignal(object)
    imageClosed = pyqtSignal(str)
    imageSaved = pyqtSignal(str)
    viewCreated = pyqtSignal(object)
    viewClosed = pyqtSignal(object)
    windowCreated = pyqtSignal()
    windowIsBeingCreated = pyqtSignal(object)
    configurationChanged = pyqtSignal()

    def setActive(self, active: bool):
        pass

    def active(self):
        return True


class View(QObject):
    def __init__(self, document: Document):
        super().__init__()
        self._document = document

    def document(self):
        return self._document

    def canvas(self):
        return Canvas(self)

    def setVisible(self):
        Krita.instance().setActiveDocument(self._document)

    def flakeToDocumentTransform(self):
        from PyQt6.QtGui import QTransform

        return QTransform()

    def flakeToCanvasTransform(self):
        from PyQt6.QtGui import QTransform

        return QTransform()


class Canvas(QObject):
    def __init__(self, view: View | None = None):
        super().__init__()
        self._view = view

    def view(self):
        return self._view

    def zoomLevel(self):
        return 1.0

    def rotation(self):
        return 0.0

    def mirror(self):
        return False


class Window(QObject):
    activeViewChanged = pyqtSignal()
    themeChanged = pyqtSignal()
    windowClosed = pyqtSignal()

    def __init__(self, qwindow=None):
        super().__init__()
        self._qwindow = qwindow
        self._views: list[View] = []

    def qwindow(self):
        return self._qwindow

    def createAction(self, name: str, text: str = "", menu: str = ""):
        return Krita.instance()._register_action(name, text)

    def views(self):
        return list(self._views)

    def addView(self, document: Document):
        view = View(document)
        self._views.append(view)
        Krita.instance()._add_document(document)
        Krita.instance().setActiveDocument(document)
        Krita.instance().notifier().viewCreated.emit(view)
        return view

    def activeView(self):
        doc = Krita.instance().activeDocument()
        for view in self._views:
            if view.document() is doc:
                return view
        return None

    def dockers(self):
        return Krita.instance().dockers()


class Extension(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)

    def setup(self):
        pass

    def createActions(self, window: Window):
        pass


class DockWidget(QDockWidget):
    def __init__(self):
        super().__init__()
        self._canvas: Canvas | None = None

    def canvas(self):
        return self._canvas

    def canvasChanged(self, canvas: Canvas):
        pass

    def _set_canvas(self, canvas: Canvas | None):
        self._canvas = canvas
        self.canvasChanged(canvas)  # type: ignore[arg-type]


class DockWidgetFactoryBase:
    class DockPosition:
        DockTornOff = -1
        DockTop = 0
        DockBottom = 1
        DockRight = 2
        DockLeft = 3
        DockMinimized = 4

    DockTornOff = -1
    DockTop = 0
    DockBottom = 1
    DockRight = 2
    DockLeft = 3
    DockMinimized = 4


class DockWidgetFactory(DockWidgetFactoryBase):
    def __init__(self, name: str, position: int, widget_class: type):
        self.name = name
        self.position = position
        self.widget_class = widget_class


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------


class Node(QObject):
    pixelDataChanged = pyqtSignal()

    def __init__(self, name: str = "Layer", node_type: str = "paintlayer"):
        super().__init__()
        self._name = name
        self._type = node_type
        self._parent: Node | None = None
        self._children: list[Node] = []  # bottom to top, like Krita
        self._document: Document | None = None
        self._visible = True
        self._locked = False
        self._opacity = 255
        self._blending_mode = "normal"
        self._unique_id = QUuid.createUuid()
        self._image: QImage | None = None  # layer pixels, positioned at _origin
        self._origin = QPoint(0, 0)
        self._color_label = 0
        self._shapes: list[Shape] = []
        self.external_id = ""  # id of the matching layer in Clip Studio, if any

    def __repr__(self):
        return f"Node({self._name!r}, {self._type})"

    # tree

    def uniqueId(self):
        return self._unique_id

    def name(self):
        return self._name

    def setName(self, name: str):
        self._name = name
        self._changed_structure()

    def type(self):
        return self._type

    def parentNode(self):
        return self._parent

    def childNodes(self):
        return list(self._children)

    def index(self):
        return self._parent._children.index(self) if self._parent else 0

    def addChildNode(self, child: Node, above: Node | None):
        if child._parent is not None:
            child._parent._children.remove(child)
        child._parent = self
        if above is None or above not in self._children:
            self._children.append(child)  # Krita: no sibling given means on top
        else:
            self._children.insert(self._children.index(above) + 1, child)
        child._attach(self._document)
        self._changed_structure()
        return True

    def removeChildNode(self, child: Node):
        if child in self._children:
            self._children.remove(child)
            child._parent = None
            self._changed_structure()
            self._changed_pixels()
            return True
        return False

    def remove(self):
        if self._parent is not None:
            doc = self._document
            self._parent.removeChildNode(self)
            if doc and doc._active_node is self:
                doc.setActiveNode(doc._top_layer())
            return True
        return False

    def duplicate(self):
        copy = Node(self._name, self._type)
        copy._visible, copy._locked = self._visible, self._locked
        copy._opacity, copy._blending_mode = self._opacity, self._blending_mode
        copy._image = self._image.copy() if self._image else None
        copy._origin = QPoint(self._origin)
        for child in self._children:
            copy._children.append(child.duplicate())
            copy._children[-1]._parent = copy
        return copy

    def _attach(self, document: Document | None):
        self._document = document
        for child in self._children:
            child._attach(document)

    def _changed_structure(self):
        if self._document is not None:
            self._document._structure_changed()

    def _changed_pixels(self):
        self.pixelDataChanged.emit()
        if self._document is not None:
            self._document._pixels_changed()

    # properties

    def visible(self):
        return self._visible

    def setVisible(self, value: bool):
        if self._visible != value:
            self._visible = value
            self._changed_structure()
            self._changed_pixels()

    def locked(self):
        return self._locked

    def setLocked(self, value: bool):
        self._locked = value

    def opacity(self):
        return self._opacity

    def setOpacity(self, value: int):
        self._opacity = max(0, min(255, int(value)))
        self._changed_pixels()

    def blendingMode(self):
        return self._blending_mode

    def setBlendingMode(self, mode: str):
        self._blending_mode = mode
        self._changed_pixels()

    def colorLabel(self):
        return self._color_label

    def setColorLabel(self, value: int):
        self._color_label = value

    def animated(self):
        return False

    def hasKeyframeAtTime(self, time: int):
        return False

    def colorDepth(self):
        return "U8"

    def colorModel(self):
        return "RGBA"

    def inheritAlpha(self):
        return False

    def position(self):
        return QPoint(self._origin)

    def move(self, x: int, y: int):
        self._origin = QPoint(x, y)
        self._changed_pixels()

    # pixels

    def bounds(self):
        if self._type == "grouplayer":
            rect = QRect()
            for child in self._children:
                rect = rect.united(child.bounds())
            return rect
        if self._image is None:
            return QRect()
        return QRect(self._origin.x(), self._origin.y(), self._image.width(), self._image.height())

    def _render(self, x: int, y: int, w: int, h: int, projection: bool) -> QImage:
        out = _empty(w, h)
        if self._type == "grouplayer" or (projection and self._children):
            painter = QPainter(out)
            for child in self._children:
                if child._visible and child._type in _drawn_types:
                    painter.setOpacity(child._opacity / 255)
                    painter.drawImage(0, 0, child._render(x, y, w, h, True))
            painter.end()
            return out
        if self._image is not None:
            painter = QPainter(out)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.drawImage(self._origin.x() - x, self._origin.y() - y, self._image)
            painter.end()
        return out

    def pixelData(self, x: int, y: int, w: int, h: int):
        if self._type in _mask_types:
            return self._mask_bytes(x, y, w, h)
        return _to_bytes(self._render(x, y, w, h, False))

    def projectionPixelData(self, x: int, y: int, w: int, h: int):
        return _to_bytes(self._render(x, y, w, h, True))

    def pixelDataAtTime(self, x: int, y: int, w: int, h: int, time: int):
        return self.pixelData(x, y, w, h)

    def _mask_bytes(self, x: int, y: int, w: int, h: int):
        img = self._render(x, y, w, h, False)
        return QByteArray(_to_bytes(img).data()[3::4])

    def setPixelData(self, value: QByteArray, x: int, y: int, w: int, h: int):
        if self._type in _mask_types and len(value) == w * h:
            alpha = value.data() if isinstance(value, QByteArray) else bytes(value)
            src = QImage(w, h, _argb)
            src.fill(Qt.GlobalColor.white)
            ptr = src.bits()
            assert ptr is not None
            ptr.setsize(src.sizeInBytes())
            buf = bytearray(bytes(ptr))
            buf[3::4] = alpha
            src = _from_bytes(bytes(buf), w, h)
        else:
            src = _from_bytes(value, w, h)
        current = self.bounds()
        target = QRect(x, y, w, h)
        area = target if current.isEmpty() else current.united(target)
        if area != current:
            grown = _empty(area.width(), area.height())
            if self._image is not None:
                painter = QPainter(grown)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                painter.drawImage(current.x() - area.x(), current.y() - area.y(), self._image)
                painter.end()
            self._image = grown
            self._origin = area.topLeft()
        assert self._image is not None
        painter = QPainter(self._image)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.drawImage(x - self._origin.x(), y - self._origin.y(), src)
        painter.end()
        self._changed_pixels()
        return True

    def cropNode(self, x: int, y: int, w: int, h: int):
        if self._image is None:
            return
        img = self._render(x, y, w, h, False)
        self._image, self._origin = img, QPoint(x, y)
        self._changed_pixels()

    def thumbnail(self, w: int, h: int):
        doc = self._document
        if doc is None:
            return _empty(w, h)
        img = self._render(0, 0, doc.width(), doc.height(), True)
        return img.scaled(
            w,
            h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def _set_image(self, image: QImage, x: int = 0, y: int = 0):
        self._image = image.convertToFormat(_argb)
        self._origin = QPoint(x, y)
        self._changed_pixels()

    # vector layers (pose tool)

    def shapes(self):
        return list(self._shapes)

    def addShapesFromSvg(self, svg: str):
        shape = Shape(svg)
        self._shapes.append(shape)
        return [shape]

    def toSvg(self):
        return ""


_drawn_types = ("paintlayer", "grouplayer", "filelayer", "vectorlayer")
_mask_types = ("transparencymask", "selectionmask")


class VectorLayer(Node):
    def __init__(self, name: str = "Vector Layer"):
        super().__init__(name, "vectorlayer")


class GroupLayer(Node):
    def __init__(self, name: str = "Group"):
        super().__init__(name, "grouplayer")


class Shape(QObject):
    def __init__(self, svg: str = ""):
        super().__init__()
        self._svg = svg
        self._z = 0
        self._name = ""

    def name(self):
        return self._name

    def setName(self, name: str):
        self._name = name

    def zIndex(self):
        return self._z

    def setZIndex(self, z: int):
        self._z = z

    def toSvg(self):
        return self._svg

    def remove(self):
        return True

    def isSelected(self):
        return False

    def select(self):
        pass


class Selection(QObject):
    def __init__(self, parent=None):
        super().__init__()
        self._x = self._y = self._w = self._h = 0
        self._data = b""  # one byte per pixel, 0..255

    def x(self):
        return self._x

    def y(self):
        return self._y

    def width(self):
        return self._w

    def height(self):
        return self._h

    def isEmpty(self):
        return self._w == 0 or self._h == 0 or not any(self._data)

    def pixelData(self, x: int, y: int, w: int, h: int):
        out = bytearray(w * h)
        x0, x1 = max(x, self._x), min(x + w, self._x + self._w)
        y0, y1 = max(y, self._y), min(y + h, self._y + self._h)
        if self._data and x0 < x1 and y0 < y1:
            n = x1 - x0
            for row in range(y0, y1):
                s = (row - self._y) * self._w + (x0 - self._x)
                d = (row - y) * w + (x0 - x)
                out[d : d + n] = self._data[s : s + n]
        return QByteArray(bytes(out))

    def setPixelData(self, data: QByteArray, x: int, y: int, w: int, h: int):
        raw = data.data() if isinstance(data, QByteArray) else bytes(data)
        self._x, self._y, self._w, self._h = x, y, w, h
        self._data = bytes(raw)
        self._trim()

    def select(self, x: int, y: int, w: int, h: int, value: int):
        self.setPixelData(QByteArray(bytes([value]) * (w * h)), x, y, w, h)

    def _trim(self):
        w, h, data = self._w, self._h, self._data
        rows = [r for r in range(h) if any(data[r * w : (r + 1) * w])]
        if not rows:
            self._x = self._y = self._w = self._h = 0
            self._data = b""
            return
        cols = [c for c in range(w) if any(data[c::w])]
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        if (x0, y0, x1, y1) != (0, 0, w, h):
            nw = x1 - x0
            self._data = b"".join(data[r * w + x0 : r * w + x0 + nw] for r in range(y0, y1))
            self._x, self._y, self._w, self._h = self._x + x0, self._y + y0, nw, y1 - y0

    def duplicate(self):
        copy = Selection()
        copy._x, copy._y, copy._w, copy._h = self._x, self._y, self._w, self._h
        copy._data = self._data
        return copy

    def invert(self):
        doc = Krita.instance().activeDocument()
        if doc is None:
            return
        w, h = doc.width(), doc.height()
        full = self.pixelData(0, 0, w, h).data()
        self.setPixelData(QByteArray(bytes(255 - v for v in full)), 0, 0, w, h)

    def clear(self):
        self._x = self._y = self._w = self._h = 0
        self._data = b""

    def to_mask_image(self, w: int, h: int) -> QImage:
        img = QImage(self.pixelData(0, 0, w, h).data(), w, h, w, QImage.Format.Format_Grayscale8)
        return img.copy()


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


class Document(QObject):
    # Signals the Studio window listens to; the plugin itself polls.
    structureChanged = pyqtSignal()
    pixelsChanged = pyqtSignal()
    selectionChanged = pyqtSignal()
    activeNodeChanged = pyqtSignal(object)

    def __init__(self, width: int = 1024, height: int = 1024, name: str = "Untitled"):
        super().__init__()
        self._width, self._height = width, height
        self._name = name
        self._filename = ""
        self._resolution = 300.0
        self._selection: Selection | None = None
        self._annotations: dict[str, QByteArray] = {}
        self._root = GroupLayer("root")
        self._root._attach(self)
        self._active_node: Node | None = None
        self._modified = False
        self._batch = 0
        self.source = ""  # where the document came from (Clip Studio file, image file)

    # dimensions

    def width(self):
        return self._width

    def height(self):
        return self._height

    def setWidth(self, w: int):
        self._width = w

    def setHeight(self, h: int):
        self._height = h

    def bounds(self):
        return QRect(0, 0, self._width, self._height)

    def resolution(self):
        return self._resolution

    def xRes(self):
        return self._resolution

    def yRes(self):
        return self._resolution

    def setResolution(self, value: float, yres: float | None = None):
        self._resolution = value

    def colorModel(self):
        return "RGBA"

    def colorDepth(self):
        return "U8"

    def colorProfile(self):
        return "sRGB-elle-V2-srgbtrc.icc"

    def name(self):
        return self._name

    def setName(self, name: str):
        self._name = name

    def fileName(self):
        return self._filename

    def setFileName(self, name: str):
        self._filename = name

    def modified(self):
        return self._modified

    def setModified(self, value: bool):
        self._modified = value

    def batchmode(self):
        return False

    def setBatchmode(self, value: bool):
        pass

    # layer tree

    def rootNode(self):
        return self._root

    def topLevelNodes(self):
        return self._root.childNodes()

    def activeNode(self):
        return self._active_node

    def setActiveNode(self, node: Node | None):
        if node is not self._active_node:
            self._active_node = node
            self.activeNodeChanged.emit(node)

    def nodeByUniqueID(self, uid: QUuid):
        for node in _traverse(self._root):
            if node.uniqueId() == uid:
                return node
        return None

    def nodeByName(self, name: str):
        for node in _traverse(self._root):
            if node.name() == name:
                return node
        return None

    def createNode(self, name: str, node_type: str):
        if node_type == "grouplayer":
            return GroupLayer(name)
        if node_type == "vectorlayer":
            return VectorLayer(name)
        return Node(name, node_type)

    def createGroupLayer(self, name: str):
        return GroupLayer(name)

    def createVectorLayer(self, name: str):
        return VectorLayer(name)

    def createTransparencyMask(self, name: str):
        return Node(name, "transparencymask")

    def createSelectionMask(self, name: str):
        return Node(name, "selectionmask")

    def _top_layer(self):
        layers = [n for n in _traverse(self._root) if n._type == "paintlayer"]
        return layers[-1] if layers else None

    # selection

    def selection(self):
        if self._selection is None or self._selection.isEmpty():
            return None
        return self._selection.duplicate()

    def setSelection(self, selection: Selection | None):
        self._selection = selection.duplicate() if selection else None
        self.selectionChanged.emit()

    # pixels

    def pixelData(self, x: int, y: int, w: int, h: int):
        return self._root.projectionPixelData(x, y, w, h)

    def projection(self, x: int = 0, y: int = 0, w: int = 0, h: int = 0):
        w, h = w or self._width, h or self._height
        return self._root._render(x, y, w, h, True)

    def thumbnail(self, w: int, h: int):
        return self.projection().scaled(
            w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )

    def refreshProjection(self):
        self.pixelsChanged.emit()

    def waitForDone(self):
        pass

    def tryBarrierLock(self):
        return True

    def unlock(self):
        pass

    def lock(self):
        pass

    def _structure_changed(self):
        self._modified = True
        self.structureChanged.emit()

    def _pixels_changed(self):
        self._modified = True
        if not self._batch:
            self.pixelsChanged.emit()

    # canvas size

    def scaleImage(self, w: int, h: int, xres: float, yres: float, strategy: str):
        sx, sy = w / self._width, h / self._height
        for node in _traverse(self._root):
            if node._image is not None:
                b = node.bounds()
                nw, nh = max(1, round(b.width() * sx)), max(1, round(b.height() * sy))
                node._image = node._image.scaled(
                    nw,
                    nh,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                node._origin = QPoint(round(b.x() * sx), round(b.y() * sy))
        self._width, self._height = w, h
        self._resolution = xres or self._resolution
        self._structure_changed()
        self._pixels_changed()

    def resizeImage(self, x: int, y: int, w: int, h: int):
        for node in _traverse(self._root):
            if node._image is not None:
                node._origin = QPoint(node._origin.x() - x, node._origin.y() - y)
        self._width, self._height = w, h
        self._structure_changed()
        self._pixels_changed()

    def crop(self, x: int, y: int, w: int, h: int):
        self.resizeImage(x, y, w, h)

    # annotations

    def annotation(self, key: str):
        return self._annotations.get(key, QByteArray())

    def annotationTypes(self):
        return list(self._annotations.keys())

    def setAnnotation(self, key: str, description: str, data: QByteArray):
        self._annotations[key] = QByteArray(data)

    def removeAnnotation(self, key: str):
        self._annotations.pop(key, None)

    # animation (Clip Studio documents are treated as still images)

    def currentTime(self):
        return 0

    def setCurrentTime(self, time: int):
        pass

    def playBackStartTime(self):
        return 0

    def playBackEndTime(self):
        return 0

    def animationLength(self):
        return 1

    def framesPerSecond(self):
        return 24

    def importAnimation(self, files: list[str], offset: int, step: int):
        return False

    # lifetime

    def save(self):
        return True

    def close(self):
        Krita.instance()._close_document(self)
        return True


def _traverse(node: Node):
    yield node
    for child in node._children:
        yield from _traverse(child)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

_icon_map = {
    "document-open": QStyle.StandardPixmap.SP_DirOpenIcon,
    "document-save": QStyle.StandardPixmap.SP_DialogSaveButton,
    "reload-preset": QStyle.StandardPixmap.SP_BrowserReload,
    "view-refresh": QStyle.StandardPixmap.SP_BrowserReload,
    "edit-delete": QStyle.StandardPixmap.SP_TrashIcon,
    "deletelayer": QStyle.StandardPixmap.SP_TrashIcon,
    "dialog-ok": QStyle.StandardPixmap.SP_DialogOkButton,
    "dialog-cancel": QStyle.StandardPixmap.SP_DialogCancelButton,
    "go-next": QStyle.StandardPixmap.SP_ArrowRight,
    "go-previous": QStyle.StandardPixmap.SP_ArrowLeft,
    "arrow-up": QStyle.StandardPixmap.SP_ArrowUp,
    "arrow-down": QStyle.StandardPixmap.SP_ArrowDown,
    "help-contents": QStyle.StandardPixmap.SP_DialogHelpButton,
}


class Krita(QObject):
    activeDocumentChanged = pyqtSignal(object)

    _instance: Krita | None = None
    _data_dir = Path.cwd() / "data"

    def __init__(self):
        super().__init__()
        self._documents: list[Document] = []
        self._active_document: Document | None = None
        self._notifier = Notifier()
        self._actions: dict[str, QAction] = {}
        self._extensions: list[Extension] = []
        self._factories: list[DockWidgetFactory] = []
        self._dockers: list[QDockWidget] = []
        self._window = Window()
        self._settings: dict[str, dict[str, str]] = {}
        self._settings_file: Path | None = None

    @staticmethod
    def instance():
        if Krita._instance is None:
            Krita._instance = Krita()
        return Krita._instance

    @classmethod
    def configure(cls, data_dir: Path):
        cls._data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        app = cls.instance()
        app._settings_file = data_dir / "studio-settings.json"
        try:
            app._settings = json.loads(app._settings_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            app._settings = {}

    def version(self):
        return "6.0.5"

    def getAppDataLocation(self):
        return str(self._data_dir)

    def readSetting(self, group: str, name: str, default: str):
        return self._settings.get(group, {}).get(name, default)

    def writeSetting(self, group: str, name: str, value: str):
        self._settings.setdefault(group, {})[name] = value
        if self._settings_file is not None:
            self._settings_file.write_text(json.dumps(self._settings, indent=2), encoding="utf-8")

    def icon(self, name: str):
        style = QApplication.style()
        if style is not None and name in _icon_map:
            return style.standardIcon(_icon_map[name])
        return QIcon.fromTheme(name)

    # actions

    def _register_action(self, name: str, text: str = ""):
        action = self._actions.get(name)
        if action is None:
            action = Action(text or name, self)
            action.setObjectName(name)
            self._actions[name] = action
        elif text:
            action.setText(text)
        return action

    def action(self, name: str):
        return self._register_action(name)

    def actions(self):
        return list(self._actions.values())

    def notifier(self):
        return self._notifier

    # extensions and dockers

    def addExtension(self, extension: Extension):
        self._extensions.append(extension)

    def extensions(self):
        return list(self._extensions)

    def addDockWidgetFactory(self, factory: DockWidgetFactory):
        self._factories.append(factory)

    def dockWidgetFactories(self):
        return list(self._factories)

    def dockers(self):
        return list(self._dockers)

    def _add_docker(self, docker: QDockWidget):
        self._dockers.append(docker)

    # windows and documents

    def activeWindow(self):
        return self._window

    def windows(self):
        return [self._window]

    def createDocument(
        self, width: int, height: int, name: str, model: str, depth: str, profile: str, res: float
    ):
        doc = Document(width, height, name)
        doc.setResolution(res)
        return doc

    def openDocument(self, filename: str):
        from PyQt6.QtGui import QImageReader

        reader = QImageReader(filename)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            return None
        doc = Document(image.width(), image.height(), Path(filename).stem)
        doc.setFileName(filename)
        layer = doc.createNode(Path(filename).stem, "paintlayer")
        layer._set_image(image)
        doc.rootNode().addChildNode(layer, None)
        doc.setActiveNode(layer)
        doc._modified = False
        return doc

    def documents(self):
        return list(self._documents)

    def activeDocument(self):
        return self._active_document

    def setActiveDocument(self, doc: Document | None):
        if doc is not None and doc not in self._documents:
            self._add_document(doc)
        if doc is not self._active_document:
            self._active_document = doc
            self.activeDocumentChanged.emit(doc)

    def _add_document(self, doc: Document):
        if doc not in self._documents:
            if doc.activeNode() is None:
                doc.setActiveNode(doc._top_layer())
            self._documents.append(doc)
            self._notifier.imageCreated.emit(doc)

    def _close_document(self, doc: Document):
        if doc in self._documents:
            self._documents.remove(doc)
            self._window._views = [v for v in self._window._views if v.document() is not doc]
            self._notifier.imageClosed.emit(doc.fileName())
            if self._active_document is doc:
                self.setActiveDocument(self._documents[-1] if self._documents else None)

    def batchmode(self):
        return False

    def setBatchmode(self, value: bool):
        pass

    def filters(self):
        return []


# ---------------------------------------------------------------------------
# Krita's slider widgets
# ---------------------------------------------------------------------------


class SliderSpinBox(QWidget):
    draggingFinished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._widget = QSpinBox(self)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._widget)
        self._slider.valueChanged.connect(self._widget.setValue)
        self._widget.valueChanged.connect(self._slider.setValue)
        self._slider.sliderReleased.connect(self.draggingFinished)

    def widget(self):
        return self._widget

    def setRange(self, minimum: int, maximum: int, compute_fast_step: bool = True):
        self._slider.setRange(minimum, maximum)
        self._widget.setRange(minimum, maximum)

    def setMinimum(self, value: int, compute_fast_step: bool = True):
        self.setRange(value, self._widget.maximum())

    def setMaximum(self, value: int, compute_fast_step: bool = True):
        self.setRange(self._widget.minimum(), value)

    def setValue(self, value: int):
        self._widget.setValue(value)

    def value(self):
        return self._widget.value()

    def setExponentRatio(self, value: float):
        pass

    def setBlockUpdateSignalOnDrag(self, block: bool):
        self._slider.setTracking(not block)

    def fastSliderStep(self):
        return self._widget.singleStep()

    def setFastSliderStep(self, value: int):
        self._widget.setSingleStep(value)

    def setSoftRange(self, minimum: int, maximum: int):
        pass

    def softMinimum(self):
        return self._widget.minimum()

    def setSoftMinimum(self, value: int):
        pass

    def softMaximum(self):
        return self._widget.maximum()

    def setSoftMaximum(self, value: int):
        pass

    def isDragging(self):
        return self._slider.isSliderDown()


class DoubleParseSpinBox(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._widget = QDoubleSpinBox(self)
        self._layout.addWidget(self._widget)

    def widget(self):
        return self._widget

    def stepBy(self, steps: int):
        self._widget.stepBy(steps)


class DoubleSliderSpinBox(DoubleParseSpinBox):
    draggingFinished = pyqtSignal()
    _scale = 1000

    def __init__(self, parent=None):
        super().__init__(parent)
        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._layout.insertWidget(0, self._slider, 1)
        self._slider.valueChanged.connect(self._from_slider)
        self._widget.valueChanged.connect(self._from_spinbox)
        self._slider.sliderReleased.connect(self.draggingFinished)

    def setRange(self, minimum: float, maximum: float, decimals: int = 0, fast: bool = True):
        self._widget.setDecimals(decimals)
        self._widget.setRange(minimum, maximum)
        self._slider.setRange(round(minimum * self._scale), round(maximum * self._scale))

    def setSoftMinimum(self, value: float):
        pass

    def setSoftMaximum(self, value: float):
        pass

    def setSingleStep(self, value: float):
        self._widget.setSingleStep(value)

    def _from_slider(self, value: int):
        v = value / self._scale
        if abs(self._widget.value() - v) > 1e-6:
            self._widget.setValue(v)

    def _from_spinbox(self, value: float):
        s = round(value * self._scale)
        if self._slider.value() != s:
            self._slider.blockSignals(True)
            self._slider.setValue(s)
            self._slider.blockSignals(False)

    def setValue(self, value: float):
        self._widget.setValue(value)

    def value(self):
        return self._widget.value()

    def isDragging(self):
        return self._slider.isSliderDown()


# Krita exposes these Qt classes through its module as well.
__all__ = ["QDoubleSpinBox", "QTimer"]
