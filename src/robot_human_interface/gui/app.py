"""Desktop entry point that establishes Qt before optional CV imports."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Sequence

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication

from .theme import APP_STYLESHEET

if TYPE_CHECKING:
    from .resources import SourceItem
    from .worker import PipelineWorker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyQt-пульт Humanoid Interface")
    parser.add_argument(
        "--maximized",
        action="store_true",
        help="открыть главное окно развёрнутым",
    )
    parser.add_argument(
        "--robot-url",
        default="ws://leonardo.local:1233",
        help="WebSocket-адрес legacy Unity-протокола (соединение не включает отправку)",
    )
    parser.add_argument("--video", help="выбрать эталон по имени или открыть файл MP4")
    parser.add_argument("--autoplay", action="store_true", help="запустить выбранный источник")
    parser.add_argument("--viewer", action="store_true", help="запустить источник и открыть MuJoCo")
    parser.add_argument("--loop", action="store_true", help="повторять видео, выбранное через --video")
    return parser


def create_application(argv: Sequence[str] | None = None) -> QApplication:
    """Create/configure QApplication before importing the application window."""

    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    qt_argv = list(argv) if argv is not None else list(sys.argv)
    app = QApplication(qt_argv)
    QCoreApplication.setOrganizationName("Humanoid Interface")
    QCoreApplication.setOrganizationDomain("humanoid-interface.local")
    QCoreApplication.setApplicationName("Humanoid Interface")
    QCoreApplication.setApplicationVersion("0.1.0")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)
    return app


def _exec_with_worker_shutdown(app: QApplication, worker: object) -> int:
    """Run Qt and cooperatively join the pipeline on every exit path."""

    shutdown_complete = False

    def shutdown_worker() -> None:
        nonlocal shutdown_complete
        if shutdown_complete:
            return
        # PipelineWorker owns camera, simulator and recorder resources.  Let
        # its normal cleanup finish; QThread.terminate() would bypass it.
        worker.request_shutdown()  # type: ignore[attr-defined]
        worker.wait()  # type: ignore[attr-defined]
        shutdown_complete = True

    app.aboutToQuit.connect(shutdown_worker)
    try:
        return int(app.exec())
    finally:
        # ``aboutToQuit`` covers QApplication.quit(); the finally block also
        # protects unusual event-loop failures and future alternate exits.
        shutdown_worker()
        app.aboutToQuit.disconnect(shutdown_worker)


def _resolve_start_video(value: str, sources: Sequence[SourceItem], *, loop: bool) -> SourceItem:
    from .resources import SourceItem

    source = next((item for item in sources if item.source_id == value), None)
    if source is None:
        path = Path(value).expanduser().resolve()
        if path.is_file() and path.suffix.casefold() == ".mp4":
            source = next((item for item in sources if item.path == str(path)), None)
            if source is None:
                source = SourceItem(f"user:{path.as_posix()}", path.stem, "user", str(path))
        else:
            matches = [item for item in sources if item.path and Path(item.path).stem == value]
            if len(matches) > 1:
                raise ValueError(f"Несколько видео называются {value!r}. Укажите точный путь к MP4.")
            if matches:
                source = matches[0]
    if source is None or not source.available:
        raise ValueError(f"Видео {value!r} не найдено. Укажите имя эталона или путь к MP4.")
    return replace(source, loop=loop)


def _open_viewer_when_ready(worker: PipelineWorker) -> None:
    def on_status(state: str, _details: str) -> None:
        if state == "READY":
            worker.viewer_status_changed.disconnect(on_status)
            worker.set_viewer_open(True)

    worker.viewer_status_changed.connect(on_status)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else list(sys.argv[1:])
    parser = build_parser()
    options = parser.parse_args(arguments)
    if options.loop and options.video is None:
        parser.error("--loop требует --video")
    app = create_application([sys.argv[0], *arguments])

    # This import intentionally happens after QApplication exists. The window
    # creates the QThread worker; only that worker imports OpenCV/MediaPipe.
    from .main_window import MainWindow
    from .resources import ResourceLocator, UserSourceStore
    from .worker import PipelineWorker

    locator, user_store = ResourceLocator(), UserSourceStore()
    source = None
    if options.video is not None:
        try:
            source = _resolve_start_video(
                options.video, (*locator.stock_videos(), *user_store.load()), loop=options.loop,
            )
        except ValueError as exc:
            parser.error(str(exc))
    worker = PipelineWorker(robot_endpoint=options.robot_url)
    window = MainWindow(locator=locator, user_store=user_store, worker=worker)
    if source is not None:
        window.source_panel.select_file_source(source)
    if options.viewer:
        _open_viewer_when_ready(worker)
    if options.maximized:
        window.showMaximized()
    else:
        window.show()
    if options.autoplay or options.viewer:
        worker.start_pipeline()
    return _exec_with_worker_shutdown(app, worker)


if __name__ == "__main__":
    raise SystemExit(main())
