"""Canvas view and layer panel of the Baron Studio window."""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QSlider,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

import krita
from ai_diffusion.localization import translate as _


def _checker() -> QPixmap:
    tile = QPixmap(16, 16)
    tile.fill(QColor(200, 200, 200))
    p = QPainter(tile)
    p.fillRect(0, 0, 8, 8, QColor(160, 160, 160))
    p.fillRect(8, 8, 8, 8, QColor(160, 160, 160))
    p.end()
    return tile


class CanvasView(QWidget):
    """Shows the active document. Draws a selection with the rectangle or lasso tool."""

    tool_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)
        self._doc: krita.Document | None = None
        self._image = QImage()
        self._mask = QImage()
        self._scale = 1.0
        self._offset = QPointF(0, 0)
        self._fit = True
        self._tool = "rect"
        self._drag_start: QPointF | None = None
        self._drag_now: QPointF | None = None
        self._lasso: list[QPointF] = []
        self._pan_from: QPointF | None = None
        self._ants = 0
        self._checker = _checker()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(30)
        self._refresh_timer.timeout.connect(self._render)
        self._ant_timer = QTimer(self)
        self._ant_timer.setInterval(150)
        self._ant_timer.timeout.connect(self._step_ants)
        self._ant_timer.start()

    # document

    def set_document(self, doc: krita.Document | None):
        if self._doc is not None:
            for signal in (self._doc.pixelsChanged, self._doc.structureChanged):
                try:
                    signal.disconnect(self.schedule_render)
                except TypeError:
                    pass
            try:
                self._doc.selectionChanged.disconnect(self._update_mask)
            except TypeError:
                pass
        self._doc = doc
        if doc is not None:
            doc.pixelsChanged.connect(self.schedule_render)
            doc.structureChanged.connect(self.schedule_render)
            doc.selectionChanged.connect(self._update_mask)
        self._fit = True
        self._render()
        self._update_mask()

    def schedule_render(self):
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def _render(self):
        self._image = self._doc.projection() if self._doc else QImage()
        if self._fit:
            self._fit_view()
        self.update()

    def _update_mask(self):
        self._mask = QImage()
        doc = self._doc
        if doc is not None and (sel := doc.selection()) is not None:
            self._mask = sel.to_mask_image(doc.width(), doc.height())
        self.update()

    def _step_ants(self):
        if not self._mask.isNull() or self._drag_start is not None or self._lasso:
            self._ants = (self._ants + 1) % 8
            self.update()

    # tools

    @property
    def tool(self):
        return self._tool

    def set_tool(self, tool: str):
        self._tool = tool
        self.tool_changed.emit(tool)

    def select_all(self):
        if doc := self._doc:
            sel = krita.Selection()
            sel.select(0, 0, doc.width(), doc.height(), 255)
            doc.setSelection(sel)

    def deselect(self):
        if doc := self._doc:
            doc.setSelection(None)

    def invert_selection(self):
        if doc := self._doc:
            sel = doc.selection() or krita.Selection()
            krita.Krita.instance().setActiveDocument(doc)
            sel.invert()
            doc.setSelection(sel)

    # view transform

    def _fit_view(self):
        if self._image.isNull():
            return
        w, h = self.width() - 20, self.height() - 20
        self._scale = max(0.02, min(w / self._image.width(), h / self._image.height()))
        iw, ih = self._image.width() * self._scale, self._image.height() * self._scale
        self._offset = QPointF((self.width() - iw) / 2, (self.height() - ih) / 2)

    def fit(self):
        self._fit = True
        self._fit_view()
        self.update()

    def actual_size(self):
        self._fit = False
        self._scale = 1.0
        self._offset = QPointF(10, 10)
        self.update()

    def _to_doc(self, p: QPointF):
        return QPointF((p.x() - self._offset.x()) / self._scale, (p.y() - self._offset.y()) / self._scale)

    def resizeEvent(self, event):
        if self._fit:
            self._fit_view()
        super().resizeEvent(event)

    def wheelEvent(self, event):
        if self._image.isNull():
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        pos = event.position()
        before = self._to_doc(pos)
        self._scale = max(0.02, min(16.0, self._scale * factor))
        self._offset = QPointF(pos.x() - before.x() * self._scale, pos.y() - before.y() * self._scale)
        self._fit = False
        self.update()

    # mouse

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._tool == "pan"
        ):
            self._pan_from = pos
            return
        if event.button() != Qt.MouseButton.LeftButton or self._doc is None:
            return
        if self._tool == "rect":
            self._drag_start = self._drag_now = self._to_doc(pos)
        elif self._tool == "lasso":
            self._lasso = [self._to_doc(pos)]
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._pan_from is not None:
            self._offset += pos - self._pan_from
            self._pan_from = pos
            self._fit = False
            self.update()
        elif self._drag_start is not None:
            self._drag_now = self._to_doc(pos)
            self.update()
        elif self._lasso:
            self._lasso.append(self._to_doc(pos))
            self.update()

    def mouseReleaseEvent(self, event):
        if self._pan_from is not None:
            self._pan_from = None
            return
        mode = _mode(event.modifiers())
        if self._drag_start is not None and self._drag_now is not None:
            rect = QRectF(self._drag_start, self._drag_now).normalized()
            self._drag_start = self._drag_now = None
            if rect.width() >= 2 and rect.height() >= 2:
                path = QPainterPath()
                path.addRect(rect)
                self._apply_path(path, mode)
            elif mode == "replace":
                self.deselect()
        elif self._lasso:
            points, self._lasso = self._lasso, []
            if len(points) > 2:
                path = QPainterPath()
                path.addPolygon(QPolygonF(points))
                path.closeSubpath()
                self._apply_path(path, mode)
        self.update()

    def _apply_path(self, path: QPainterPath, mode: str):
        doc = self._doc
        if doc is None:
            return
        w, h = doc.width(), doc.height()
        mask = QImage(w, h, QImage.Format.Format_Grayscale8)
        mask.fill(0)
        current = doc.selection()
        if current is not None and mode != "replace":
            mask = current.to_mask_image(w, h)
        p = QPainter(mask)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0) if mode == "subtract" else QColor(255, 255, 255))
        p.drawPath(path)
        p.end()
        ptr = mask.constBits()
        assert ptr is not None
        ptr.setsize(mask.sizeInBytes())
        stride = mask.bytesPerLine()
        raw = bytes(ptr)
        data = b"".join(raw[y * stride : y * stride + w] for y in range(h))
        sel = krita.Selection()
        from PyQt6.QtCore import QByteArray

        sel.setPixelData(QByteArray(data), 0, 0, w, h)
        doc.setSelection(sel if not sel.isEmpty() else None)

    # painting

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(60, 60, 64))
        if self._image.isNull():
            p.setPen(QColor(200, 200, 200))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                _("Open a picture, create a canvas or take the canvas from Clip Studio Paint"),
            )
            return
        target = QRectF(
            self._offset.x(),
            self._offset.y(),
            self._image.width() * self._scale,
            self._image.height() * self._scale,
        )
        p.fillRect(target, QBrush(self._checker))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._scale < 1)
        p.drawImage(target, self._image)
        p.setTransform(p.transform().translate(self._offset.x(), self._offset.y()).scale(self._scale, self._scale))
        if not self._mask.isNull():
            self._draw_mask(p)
        pen = QPen(QColor(255, 255, 255), 0, Qt.PenStyle.DashLine)
        pen.setDashOffset(self._ants)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self._drag_start is not None and self._drag_now is not None:
            p.drawRect(QRectF(self._drag_start, self._drag_now).normalized())
        if self._lasso:
            p.drawPolyline(QPolygonF(self._lasso))

    def _draw_mask(self, p: QPainter):
        # Dim the unselected area and outline the selection.
        overlay = QImage(self._mask.width(), self._mask.height(), QImage.Format.Format_ARGB32)
        overlay.fill(QColor(0, 0, 0, 110))
        alpha = self._mask.convertToFormat(QImage.Format.Format_Alpha8)
        op = QPainter(overlay)
        op.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
        op.drawImage(0, 0, alpha)
        op.end()
        p.drawImage(0, 0, overlay)


def _mode(modifiers) -> str:
    if modifiers & Qt.KeyboardModifier.ShiftModifier:
        return "add"
    if modifiers & Qt.KeyboardModifier.AltModifier:
        return "subtract"
    return "replace"


class LayerPanel(QWidget):
    """Layer list of the active document: visibility, active layer, order, opacity."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._doc: krita.Document | None = None
        self._updating = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        self._tree = QTreeWidget(self)
        self._tree.setHeaderHidden(True)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tree.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        self._tree.itemChanged.connect(self._item_changed)
        self._tree.currentItemChanged.connect(self._current_changed)
        layout.addWidget(self._tree, 1)

        self._opacity = QSlider(Qt.Orientation.Horizontal, self)
        self._opacity.setRange(0, 100)
        self._opacity.setToolTip(_("Layer opacity"))
        self._opacity.valueChanged.connect(self._opacity_changed)
        layout.addWidget(self._opacity)

        buttons = QHBoxLayout()
        for text, tip, slot in (
            ("+", _("New layer"), self._new_layer),
            ("▲", _("Move layer up"), lambda: self._move(1)),
            ("▼", _("Move layer down"), lambda: self._move(-1)),
            ("⧉", _("Duplicate layer"), self._duplicate),
            ("✕", _("Delete layer"), self._delete),
        ):
            b = QToolButton(self)
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch()
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.rebuild)

    def set_document(self, doc: krita.Document | None):
        if self._doc is not None:
            try:
                self._doc.structureChanged.disconnect(self._schedule)
                self._doc.activeNodeChanged.disconnect(self._schedule)
            except TypeError:
                pass
        self._doc = doc
        if doc is not None:
            doc.structureChanged.connect(self._schedule)
            doc.activeNodeChanged.connect(self._schedule)
        self.rebuild()

    def _schedule(self, *args):
        if not self._timer.isActive():
            self._timer.start()

    def rebuild(self):
        self._updating = True
        self._tree.clear()
        doc = self._doc
        if doc is not None:
            active = doc.activeNode()
            for node in reversed(doc.rootNode().childNodes()):
                self._add(None, node, active)
            self._tree.expandAll()
            if active is not None:
                self._opacity.setValue(round(active.opacity() * 100 / 255))
        self._updating = False

    def _add(self, parent: QTreeWidgetItem | None, node: krita.Node, active):
        item = QTreeWidgetItem([node.name()])
        item.setData(0, Qt.ItemDataRole.UserRole, node)
        item.setFlags(
            item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable
        )
        item.setCheckState(
            0, Qt.CheckState.Checked if node.visible() else Qt.CheckState.Unchecked
        )
        item.setToolTip(0, f"{node.name()} ({node.type()})")
        if node.type() in ("transparencymask", "selectionmask"):
            item.setForeground(0, QColor(140, 140, 200))
        if parent is None:
            self._tree.addTopLevelItem(item)
        else:
            parent.addChild(item)
        if node is active:
            self._tree.setCurrentItem(item)
        for child in reversed(node.childNodes()):
            self._add(item, child, active)

    def _node(self, item: QTreeWidgetItem | None) -> krita.Node | None:
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _item_changed(self, item: QTreeWidgetItem, column: int):
        if self._updating or (node := self._node(item)) is None:
            return
        visible = item.checkState(0) == Qt.CheckState.Checked
        if node.visible() != visible:
            node.setVisible(visible)
        if item.text(0) != node.name():
            node.setName(item.text(0))

    def _current_changed(self, current, previous):
        if self._updating or self._doc is None:
            return
        if (node := self._node(current)) is not None:
            self._doc.setActiveNode(node)
            self._updating = True
            self._opacity.setValue(round(node.opacity() * 100 / 255))
            self._updating = False

    def _opacity_changed(self, value: int):
        if not self._updating and self._doc and (node := self._doc.activeNode()):
            node.setOpacity(round(value * 255 / 100))

    def _new_layer(self):
        if doc := self._doc:
            node = doc.createNode(_("Layer"), "paintlayer")
            active = doc.activeNode()
            parent = active.parentNode() if active else doc.rootNode()
            (parent or doc.rootNode()).addChildNode(node, active)
            doc.setActiveNode(node)

    def _move(self, step: int):
        doc = self._doc
        if doc is None or (node := doc.activeNode()) is None or (parent := node.parentNode()) is None:
            return
        siblings = parent.childNodes()
        i = siblings.index(node) + step
        if 0 <= i < len(siblings):
            parent._children.remove(node)
            parent._children.insert(i, node)
            parent._changed_structure()
            parent._changed_pixels()

    def _duplicate(self):
        doc = self._doc
        if doc and (node := doc.activeNode()) and (parent := node.parentNode()):
            copy = node.duplicate()
            copy.setName(node.name() + " " + _("copy"))
            parent.addChildNode(copy, node)
            doc.setActiveNode(copy)

    def _delete(self):
        if self._doc and (node := self._doc.activeNode()):
            node.remove()


__all__ = ["CanvasView", "LayerPanel", "QPoint", "QRect"]
