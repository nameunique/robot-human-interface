from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QObject, pyqtSignal

from robot_human_interface.gui.app import _open_viewer_when_ready, _resolve_start_video
from robot_human_interface.gui.resources import ResourceLocator, UserSourceStore
from robot_human_interface.gui.widgets import SourcePanel


def test_startup_catalog_video_selects_card_with_explicit_loop(qtbot, tmp_path) -> None:
    locator = ResourceLocator()
    panel = SourcePanel(locator, UserSourceStore(tmp_path))
    qtbot.addWidget(panel)
    source = _resolve_start_video("dvids_stationary_squat", panel.file_sources(), loop=True)

    with qtbot.waitSignal(panel.source_selected, timeout=1000) as signal:
        panel.select_file_source(source)

    assert signal.args == [source]
    assert panel.current_source == source
    assert panel.reference_list.currentItem() is not None
    assert panel.tabs.currentWidget() is panel.reference_list
    assert source.source_id == "reference:external/dvids_stationary_squat.mp4"
    assert source.loop
    assert not _resolve_start_video(source.source_id, panel.file_sources(), loop=False).loop


def test_startup_local_video_is_selected_without_persisting_path(qtbot, tmp_path) -> None:
    video = tmp_path / "Мой ролик.mp4"
    video.touch()
    store = UserSourceStore(tmp_path)
    panel = SourcePanel(ResourceLocator(), store)
    qtbot.addWidget(panel)
    source = _resolve_start_video(str(video), panel.file_sources(), loop=False)
    panel.select_file_source(source)

    assert panel.current_source == source
    assert source.kind == "user"
    assert panel.user_list.currentItem() is not None
    assert store.load() == ()


def test_viewer_opens_only_on_first_ready_status() -> None:
    class Worker(QObject):
        viewer_status_changed = pyqtSignal(str, str)

        def __init__(self) -> None:
            super().__init__()
            self.requests: list[bool] = []

        def set_viewer_open(self, enabled: bool) -> None:
            self.requests.append(enabled)

    worker = Worker()
    _open_viewer_when_ready(worker)
    worker.viewer_status_changed.emit("UNAVAILABLE", "")
    worker.viewer_status_changed.emit("INITIALIZING", "")
    assert not worker.requests

    worker.viewer_status_changed.emit("READY", "")
    worker.viewer_status_changed.emit("OPEN", "")
    worker.viewer_status_changed.emit("READY", "")
    assert worker.requests == [True]
