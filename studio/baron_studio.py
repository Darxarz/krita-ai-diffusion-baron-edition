"""Baron Studio: the Baron plugin in its own window, next to Clip Studio Paint.

The plugin code (ai_diffusion) runs unchanged. `studio/host/krita` stands in for Krita's API,
this window plays the part of Krita's main window, and `csp_bridge` moves layers between the
Studio document and Clip Studio Paint.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

studio_dir = Path(__file__).resolve().parent
app_root = studio_dir.parent
sys.path.insert(0, str(studio_dir / "host"))
sys.path.insert(1, str(app_root))
sys.path.insert(2, str(studio_dir.parent))

from PyQt6.QtCore import QSize, Qt, QTimer  # noqa: E402
from PyQt6.QtGui import QAction, QCloseEvent, QIcon, QImage, QKeySequence  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QMainWindow,
    QMessageBox,
    QSpinBox,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

import krita  # noqa: E402  (the Studio host module)

studio_version = "0.1.0"


def data_location() -> Path:
    if custom := os.environ.get("BARON_STUDIO_DATA"):
        return Path(custom)
    return app_root / "data"


def bootstrap(app: QApplication):
    # Same application name as Krita, so the first start takes over the settings, styles and
    # login of an installed Krita plugin (see util._get_user_data_dir).
    app.setApplicationName("krita")
    app.setOrganizationName("")
    krita.Krita.configure(data_location())

    import ai_diffusion  # noqa: F401  registers the extension and docker factories with the host

    from ai_diffusion.localization import translate

    return translate


class NewCanvasDialog(QDialog):
    def __init__(self, parent, _):
        super().__init__(parent)
        self.setWindowTitle(_("New canvas"))
        form = QFormLayout(self)
        self.width_box = QSpinBox(self)
        self.height_box = QSpinBox(self)
        for box, value in ((self.width_box, 1024), (self.height_box, 1024)):
            box.setRange(64, 16384)
            box.setSingleStep(64)
            box.setValue(value)
        form.addRow(_("Width"), self.width_box)
        form.addRow(_("Height"), self.height_box)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class StudioWindow(QMainWindow):
    def __init__(self, _):
        super().__init__()
        from studio.canvas import CanvasView, LayerPanel

        self._ = _
        self.app = krita.Krita.instance()
        self.app.activeWindow()._qwindow = self
        self.setWindowTitle(f"Baron Studio {studio_version}")
        self.resize(1600, 1000)
        self.setDockNestingEnabled(True)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.tabs = QTabBar(central)
        self.tabs.setTabsClosable(True)
        self.tabs.setExpanding(False)
        self.tabs.setDocumentMode(True)
        self.tabs.currentChanged.connect(self._tab_selected)
        self.tabs.tabCloseRequested.connect(self._tab_close)
        layout.addWidget(self.tabs)
        self.canvas = CanvasView(central)
        layout.addWidget(self.canvas, 1)
        self.setCentralWidget(central)

        self.layers = LayerPanel(self)
        self.layers_dock = QDockWidget(_("Layers"), self)
        self.layers_dock.setObjectName("studio_layers")
        self.layers_dock.setWidget(self.layers)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.layers_dock)

        self.bridge = None
        self._create_dockers()
        self._create_menus()

        self.app.activeDocumentChanged.connect(self._active_document_changed)
        self.app.notifier().imageCreated.connect(self._document_added)
        self.app.notifier().imageClosed.connect(lambda _name: self._rebuild_tabs())

    # dockers registered by the plugin

    def _create_dockers(self):
        positions = krita.DockWidgetFactoryBase.DockPosition
        right_docks: list[QDockWidget] = []
        self.plugin_docks: list[QDockWidget] = []
        for factory in self.app.dockWidgetFactories():
            try:
                dock = factory.widget_class()
            except Exception:
                traceback.print_exc()
                continue
            dock.setObjectName(factory.name)
            self.app._add_docker(dock)
            self.plugin_docks.append(dock)
            if factory.position == positions.DockLeft:
                self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
            else:
                self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
                right_docks.append(dock)
            if factory.position == positions.DockMinimized:
                dock.hide()
        visible = [d for d in right_docks if not d.isHidden()]
        for other in visible[1:]:
            self.tabifyDockWidget(visible[0], other)
        if visible:
            visible[0].raise_()
            self.resizeDocks(visible[:1], [520], Qt.Orientation.Horizontal)
        self.resizeDocks([self.layers_dock], [260], Qt.Orientation.Horizontal)

    # menus

    def _action(self, menu, text: str, slot, shortcut: str | None = None, checkable=False):
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.setCheckable(checkable)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _create_menus(self):
        _ = self._
        bar = self.menuBar()
        assert bar is not None

        file_menu = bar.addMenu(_("File"))
        assert file_menu is not None
        self._action(file_menu, _("New canvas..."), self.new_canvas, "Ctrl+N")
        self._action(file_menu, _("Open picture..."), self.open_picture, "Ctrl+O")
        self._action(file_menu, _("Save picture as..."), self.save_picture, "Ctrl+Shift+S")
        file_menu.addSeparator()
        self._action(file_menu, _("Close canvas"), self.close_document, "Ctrl+W")
        self._action(file_menu, _("Quit"), self.close, "Ctrl+Q")

        csp = bar.addMenu("Clip Studio Paint")
        assert csp is not None
        self._action(csp, _("Take canvas from Clip Studio"), self.csp_take, "F5")
        self._action(csp, _("Send result to Clip Studio"), self.csp_send, "F6")
        csp.addSeparator()
        self._action(csp, _("How the connection works"), self.csp_help)

        sel = bar.addMenu(_("Select"))
        assert sel is not None
        self.rect_tool = self._action(
            sel, _("Rectangle selection"), lambda: self._set_tool("rect"), "M", True
        )
        self.lasso_tool = self._action(
            sel, _("Freehand selection"), lambda: self._set_tool("lasso"), "L", True
        )
        self.pan_tool = self._action(sel, _("Pan"), lambda: self._set_tool("pan"), "H", True)
        self.rect_tool.setChecked(True)
        sel.addSeparator()
        self._action(sel, _("Select all"), self.canvas.select_all, "Ctrl+A")
        self._action(sel, _("Deselect"), self.canvas.deselect, "Ctrl+Shift+A")
        self._action(sel, _("Invert selection"), self.canvas.invert_selection, "Ctrl+I")

        view = bar.addMenu(_("View"))
        assert view is not None
        self._action(view, _("Fit to window"), self.canvas.fit, "Ctrl+0")
        self._action(view, _("Actual pixels"), self.canvas.actual_size, "Ctrl+1")
        view.addSeparator()
        view.addAction(self.layers_dock.toggleViewAction())
        for dock in self.plugin_docks:
            toggle = dock.toggleViewAction()
            if toggle is not None:
                toggle.setText(dock.windowTitle() or dock.objectName())
                view.addAction(toggle)

        plugin = bar.addMenu(_("AI Image Generation"))
        assert plugin is not None
        shortcuts = {
            "ai_diffusion_generate": "Ctrl+Return",
            "ai_diffusion_apply": "Ctrl+Shift+Return",
            "ai_diffusion_cancel": "Escape",
            "ai_diffusion_toggle_preview": "Ctrl+Shift+P",
        }
        for extension in self.app.extensions():
            extension.createActions(self.app.activeWindow())
        for action in self.app.actions():
            name = action.objectName()
            if name == "ai_diffusion_settings":
                action.setText(_("Settings"))
            elif not action.text() or action.text() == name:
                action.setText(name.removeprefix("ai_diffusion_").replace("_", " ").capitalize())
            if name in shortcuts:
                action.setShortcut(QKeySequence(shortcuts[name]))
                action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            self.addAction(action)
            plugin.addAction(action)

    def _set_tool(self, tool: str):
        self.canvas.set_tool(tool)
        self.rect_tool.setChecked(tool == "rect")
        self.lasso_tool.setChecked(tool == "lasso")
        self.pan_tool.setChecked(tool == "pan")

    # documents

    def _document_added(self, doc):
        self._rebuild_tabs()

    def _rebuild_tabs(self):
        self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        active = self.app.activeDocument()
        for i, doc in enumerate(self.app.documents()):
            self.tabs.addTab(doc.name() or self._("Untitled"))
            self.tabs.setTabData(i, doc)
            if doc is active:
                self.tabs.setCurrentIndex(i)
        self.tabs.blockSignals(False)

    def _tab_selected(self, index: int):
        if index >= 0:
            self.app.setActiveDocument(self.tabs.tabData(index))

    def _tab_close(self, index: int):
        doc = self.tabs.tabData(index)
        if doc is not None:
            doc.close()
        self._rebuild_tabs()

    def _active_document_changed(self, doc):
        self.canvas.set_document(doc)
        self.layers.set_document(doc)
        view = None
        if doc is not None:
            window = self.app.activeWindow()
            view = next((v for v in window.views() if v.document() is doc), None)
            if view is None:
                view = krita.View(doc)
                window._views.append(view)
        canvas = krita.Canvas(view)
        for dock in self.app.dockers():
            if isinstance(dock, krita.DockWidget):
                try:
                    dock._set_canvas(canvas if view else None)
                except Exception:
                    traceback.print_exc()
        self._rebuild_tabs()
        title = f"Baron Studio {studio_version}"
        self.setWindowTitle(f"{doc.name()} — {title}" if doc else title)

    def show_document(self, doc):
        self.app.activeWindow().addView(doc)

    def new_canvas(self):
        dialog = NewCanvasDialog(self, self._)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        w, h = dialog.width_box.value(), dialog.height_box.value()
        doc = self.app.createDocument(w, h, self._("Canvas"), "RGBA", "U8", "", 300.0)
        background = doc.createNode(self._("Background"), "paintlayer")
        img = QImage(w, h, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.white)
        background._set_image(img)
        doc.rootNode().addChildNode(background, None)
        doc.setActiveNode(background)
        self.show_document(doc)

    def open_picture(self):
        path, _filter = QFileDialog.getOpenFileName(
            self,
            self._("Open picture"),
            "",
            "Images (*.clip *.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path):
        if path.suffix.lower() == ".clip":
            self._bridge().open_clip(path)
            return
        else:
            doc = self.app.openDocument(str(path))
        if doc is None:
            QMessageBox.warning(self, "Baron Studio", self._("Could not open the picture"))
            return
        self.show_document(doc)

    def save_picture(self):
        doc = self.app.activeDocument()
        if doc is None:
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, self._("Save picture"), f"{doc.name()}.png", "PNG (*.png);;JPEG (*.jpg)"
        )
        if path:
            doc.projection().save(path)

    def close_document(self):
        if doc := self.app.activeDocument():
            doc.close()

    # Clip Studio Paint

    def _bridge(self):
        if self.bridge is None:
            from studio.csp_bridge import ClipStudioBridge

            self.bridge = ClipStudioBridge(self)
        return self.bridge

    def csp_take(self):
        self._bridge().take_canvas()

    def csp_send(self):
        self._bridge().send_result()

    def csp_help(self):
        self._bridge().show_help()

    # lifetime

    def closeEvent(self, event: QCloseEvent):
        self.app.notifier().applicationClosing.emit()
        super().closeEvent(event)


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    icon = app_root / "ai_diffusion" / "icons" / "logo-128.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    _ = bootstrap(app)

    window = StudioWindow(_)
    for extension in window.app.extensions():
        extension.setup()
    window.show()
    window.setIconSize(QSize(20, 20))
    for arg in sys.argv[1:]:
        if Path(arg).exists():
            QTimer.singleShot(0, lambda p=Path(arg): window.open_path(p))
    if shot := os.environ.get("BARON_STUDIO_SCREENSHOT"):
        def grab():
            window.grab().save(shot)
            app.quit()

        QTimer.singleShot(int(os.environ.get("BARON_STUDIO_SCREENSHOT_DELAY", "8000")), grab)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
