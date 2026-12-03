"""VisageWeave Desktop Media Workbench (PySide6: Live WebRTC + Server File Job + Local Offline)."""

from __future__ import annotations

import contextlib
import mimetypes
import queue as _py_queue
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
import cv2
import httpx
import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPixmap

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget

    _HAS_QT_MULTIMEDIA = True
except ImportError:
    QAudioOutput = None  # type: ignore[assignment,misc]
    QMediaPlayer = None  # type: ignore[assignment,misc]
    QVideoWidget = None  # type: ignore[assignment,misc]
    _HAS_QT_MULTIMEDIA = False
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from packages.face_core.arcface import average_embeddings
from packages.face_core.offline import process_image_file, process_video_file
from packages.face_core.pipeline import FacePipeline
from packages.face_core.types import ProcessorOptions
from packages.model_registry import ModelRegistry

from .camera import SingleOwnerCamera, enumerate_cameras
from .i18n import tr
from .virtual_cam import VirtualCameraOutput
from .webrtc_client import DesktopWebRTCClient


def _resource_path(rel: str) -> Path:
    """Resolve bundled resources across PyInstaller (_MEIPASS), repo root, and CWD (Win/macOS/Linux)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        cand = Path(meipass) / rel
        if cand.exists():
            return cand
    repo_cand = Path(__file__).resolve().parents[2] / rel
    if repo_cand.exists():
        return repo_cand
    return Path(rel)


def _bgr_to_qpixmap_raw(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class AspectFitLabel(QLabel):
    """QLabel that ALWAYS paints its pixmap aspect-fitted inside contentsRect (zero cropping at any size/DPR)."""

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self._source_pixmap: QPixmap | None = None
        self._ambient_pixmap: QPixmap | None = None
        self._fill_mode: Literal["fit", "fill"] = "fit"
        self._ambient_blur: bool = True
        self._is_dark: bool = True
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def set_fill_mode(self, mode: Literal["fit", "fill"], *, ambient_blur: bool = True) -> None:
        if self._fill_mode != mode or self._ambient_blur != ambient_blur:
            self._fill_mode = mode
            self._ambient_blur = ambient_blur
            self.update()

    def set_dark_theme(self, is_dark: bool) -> None:
        if self._is_dark != is_dark:
            self._is_dark = is_dark
            self.update()

    def setPixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = None if pixmap.isNull() else pixmap
        self._ambient_pixmap = None
        super().setPixmap(QPixmap())
        self.update()

    def clear(self) -> None:
        self._source_pixmap = None
        self._ambient_pixmap = None
        super().clear()
        self.update()

    def has_image(self) -> bool:
        return self._source_pixmap is not None and not self._source_pixmap.isNull()

    def _get_ambient_pixmap(self) -> QPixmap | None:
        if self._ambient_pixmap is not None:
            return self._ambient_pixmap
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return None
        tiny = self._source_pixmap.scaled(
            64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
        ).toImage().convertToFormat(QImage.Format.Format_RGB888)
        w, h, bpl = tiny.width(), tiny.height(), tiny.bytesPerLine()
        if w < 2 or h < 2:
            return None
        ptr = tiny.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))[:, : w * 3].reshape((h, w, 3)).copy()
        blurred = cv2.GaussianBlur(arr, (15, 15), 0)
        qimg = QImage(blurred.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._ambient_pixmap = QPixmap.fromImage(qimg)
        return self._ambient_pixmap

    def paintEvent(self, event) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = self.contentsRect()
        if rect.width() > 0 and rect.height() > 0:
            painter.setClipRect(rect)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            target_w = max(1, int(rect.width() * dpr))
            target_h = max(1, int(rect.height() * dpr))
            if self._fill_mode == "fill":
                scaled = self._source_pixmap.scaled(
                    target_w,
                    target_h,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
                scaled.setDevicePixelRatio(dpr)
                draw_w = scaled.width() / dpr
                draw_h = scaled.height() / dpr
                x = rect.x() + int((rect.width() - draw_w) * 0.5)
                y = rect.y() + int((rect.height() - draw_h) * 0.5)
                painter.drawPixmap(x, y, scaled)
            else:
                scaled = self._source_pixmap.scaled(
                    target_w,
                    target_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                scaled.setDevicePixelRatio(dpr)
                draw_w = scaled.width() / dpr
                draw_h = scaled.height() / dpr
                if self._ambient_blur and (draw_w < rect.width() - 2 or draw_h < rect.height() - 2):
                    amb = self._get_ambient_pixmap()
                    if amb is not None:
                        amb_scaled = amb.scaled(
                            target_w,
                            target_h,
                            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                        amb_scaled.setDevicePixelRatio(dpr)
                        ax = rect.x() + int((rect.width() - amb_scaled.width() / dpr) * 0.5)
                        ay = rect.y() + int((rect.height() - amb_scaled.height() / dpr) * 0.5)
                        painter.save()
                        painter.setOpacity(0.45 if self._is_dark else 0.32)
                        painter.drawPixmap(ax, ay, amb_scaled)
                        painter.restore()
                x = rect.x() + int((rect.width() - draw_w) * 0.5)
                y = rect.y() + int((rect.height() - draw_h) * 0.5)
                painter.drawPixmap(x, y, scaled)
        painter.end()


def _bgr_to_pixmap(bgr: np.ndarray, _target_lbl: QLabel) -> QPixmap:
    return _bgr_to_qpixmap_raw(bgr)


DARK_QSS = """
QMainWindow, QDialog { background-color: #0b1120; color: #e2e8f0; font-family: "PingFang SC", "SF Pro Text", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; font-size: 13px; }
QWidget { color: #e2e8f0; font-family: "PingFang SC", "SF Pro Text", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; font-size: 13px; }
QLabel, QCheckBox { background-color: transparent; }
QScrollArea { background-color: transparent; border: none; }
QScrollArea > QWidget > QWidget { background-color: transparent; }
QFrame#panel { background-color: #131c31; border: 1px solid #1e293b; border-radius: 12px; }
QFrame#panel[pip="true"] { background-color: #0b1120; border: 2px solid #3b82f6; border-radius: 10px; }
QFrame#settingsCard { background-color: #131c31; border: 1px solid #1e293b; border-radius: 10px; }
QLabel#previewHdr { background-color: #0f172a; color: #94a3b8; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }
QLabel#programHdr { background-color: #0f172a; color: #93c5fd; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }
QLabel#programBadge { background-color: #1e293b; color: #cbd5e1; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }
QLabel#stageBox { background-color: #070b14; border: 1px solid #1e293b; border-radius: 8px; color: #94a3b8; padding: 2px; }
QLabel#srcThumb { background-color: #070b14; border: 1px solid #334155; border-radius: 6px; color: #94a3b8; }
QLabel#mutedText { color: #94a3b8; font-size: 12px; }
QPushButton { background-color: #1e293b; border: 1px solid #334155; border-radius: 7px; padding: 7px 10px; color: #f8fafc; font-weight: 500; }
QPushButton:hover { background-color: #273549; border-color: #475569; }
QPushButton:pressed { background-color: #1e293b; }
QPushButton:checked, QPushButton#primary { background-color: #2563eb; border-color: #3b82f6; font-weight: 600; }
QPushButton#primary:hover { background-color: #1d4ed8; }
QPushButton#danger { background-color: #991b1b; border-color: #b91c1c; }
QPushButton:disabled { color: #64748b; background-color: #0f172a; border-color: #1e293b; }
QLineEdit, QComboBox { background-color: #0b1120; border: 1px solid #334155; border-radius: 7px; padding: 6px 10px; color: #f8fafc; }
QLineEdit:focus, QComboBox:focus { border-color: #3b82f6; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background-color: #0f172a; color: #f1f5f9; border: 1px solid #334155; border-radius: 6px; padding: 4px; selection-background-color: #2563eb; selection-color: #ffffff; outline: 0; }
QComboBox QAbstractItemView::item { background-color: #0f172a; color: #f1f5f9; padding: 6px 10px; border-radius: 4px; }
QComboBox QAbstractItemView::item:selected, QComboBox QAbstractItemView::item:hover { background-color: #2563eb; color: #ffffff; }
QMenu { background-color: #0f172a; color: #f1f5f9; border: 1px solid #334155; padding: 4px; }
QMenu::item { background-color: transparent; color: #f1f5f9; padding: 6px 16px; border-radius: 4px; }
QMenu::item:selected { background-color: #2563eb; color: #ffffff; }
QCheckBox:disabled { color: #64748b; }
QSlider::groove:horizontal { height: 4px; background: #1e293b; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #3b82f6; border-radius: 2px; }
QSlider::handle:horizontal { background: #f8fafc; border: 1px solid #cbd5e1; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QProgressBar { background-color: #1e293b; border-radius: 5px; text-align: center; height: 14px; font-size: 11px; }
QProgressBar::chunk { background-color: #2563eb; border-radius: 5px; }
QScrollBar:vertical { background: transparent; width: 7px; margin: 2px 1px; }
QScrollBar::handle:vertical { background: rgba(148, 163, 184, 0.35); min-height: 28px; border-radius: 3px; }
QScrollBar::handle:vertical:hover { background: rgba(148, 163, 184, 0.58); }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; height: 0px; border: none; }
QScrollBar:horizontal { background: transparent; height: 7px; margin: 1px 2px; }
QScrollBar::handle:horizontal { background: rgba(148, 163, 184, 0.35); min-width: 28px; border-radius: 3px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; width: 0px; border: none; }
"""

LIGHT_QSS = """
QMainWindow, QDialog { background-color: #f1f5f9; color: #0f172a; font-family: "PingFang SC", "SF Pro Text", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; font-size: 13px; }
QWidget { color: #0f172a; font-family: "PingFang SC", "SF Pro Text", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; font-size: 13px; }
QLabel, QCheckBox { background-color: transparent; color: #0f172a; }
QCheckBox:disabled { color: #94a3b8; }
QScrollArea { background-color: transparent; border: none; }
QScrollArea > QWidget > QWidget { background-color: transparent; }
QFrame#panel { background-color: #ffffff; border: 1px solid #dbe2ea; border-radius: 12px; }
QFrame#panel[pip="true"] { background-color: #ffffff; border: 2px solid #2563eb; border-radius: 10px; }
QFrame#settingsCard { background-color: #ffffff; border: 1px solid #dbe2ea; border-radius: 10px; }
QLabel#previewHdr { background-color: #f1f5f9; color: #475569; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }
QLabel#programHdr { background-color: #eff6ff; color: #1d4ed8; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }
QLabel#programBadge { background-color: #e2e8f0; color: #334155; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }
QLabel#stageBox { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; color: #64748b; padding: 2px; }
QLabel#srcThumb { background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; color: #64748b; }
QLabel#mutedText { color: #64748b; font-size: 12px; }
QPushButton { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 7px; padding: 7px 10px; color: #0f172a; font-weight: 500; }
QPushButton:hover { background-color: #f8fafc; border-color: #94a3b8; }
QPushButton:pressed { background-color: #e2e8f0; }
QPushButton:checked, QPushButton#primary { background-color: #2563eb; border-color: #2563eb; color: #ffffff; font-weight: 600; }
QPushButton#primary:hover { background-color: #1d4ed8; }
QPushButton#danger { background-color: #dc2626; border-color: #b91c1c; color: #ffffff; }
QPushButton:disabled { color: #94a3b8; background-color: #f8fafc; border-color: #e2e8f0; }
QLineEdit, QComboBox { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 7px; padding: 6px 10px; color: #0f172a; }
QLineEdit:focus, QComboBox:focus { border-color: #2563eb; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background-color: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; selection-background-color: #2563eb; selection-color: #ffffff; outline: 0; }
QComboBox QAbstractItemView::item { background-color: #ffffff; color: #0f172a; padding: 6px 10px; border-radius: 4px; }
QComboBox QAbstractItemView::item:selected, QComboBox QAbstractItemView::item:hover { background-color: #2563eb; color: #ffffff; }
QMenu { background-color: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; padding: 4px; }
QMenu::item { background-color: transparent; color: #0f172a; padding: 6px 16px; border-radius: 4px; }
QMenu::item:selected { background-color: #2563eb; color: #ffffff; }
QSlider::groove:horizontal { height: 4px; background: #cbd5e1; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #2563eb; border-radius: 2px; }
QSlider::handle:horizontal { background: #ffffff; border: 1px solid #94a3b8; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QProgressBar { background-color: #e2e8f0; border-radius: 5px; text-align: center; height: 14px; font-size: 11px; color: #0f172a; }
QProgressBar::chunk { background-color: #2563eb; border-radius: 5px; }
QScrollBar:vertical { background: transparent; width: 7px; margin: 2px 1px; }
QScrollBar::handle:vertical { background: rgba(100, 116, 139, 0.38); min-height: 28px; border-radius: 3px; }
QScrollBar::handle:vertical:hover { background: rgba(100, 116, 139, 0.62); }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; height: 0px; border: none; }
QScrollBar:horizontal { background: transparent; height: 7px; margin: 1px 2px; }
QScrollBar::handle:horizontal { background: rgba(100, 116, 139, 0.38); min-width: 28px; border-radius: 3px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; width: 0px; border: none; }
"""


_VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".m4v")


class InlineVideoPlayer(QWidget):
    """Lightweight native QtMultimedia video player for Desktop stage panes."""

    sync_clicked = Signal()

    def __init__(self, *, show_sync_btn: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current_path: str | None = None
        self._seeking = False
        self._pause_on_first_frame = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumSize(140, 120)
        self.video_widget.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
        lay.addWidget(self.video_widget, 1)

        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(4, 0, 4, 2)
        ctrl.setSpacing(6)

        self.btn_play = QPushButton("▶")
        self.btn_play.setFixedWidth(30)
        self.btn_play.setStyleSheet("padding: 2px 4px; font-size: 12px;")
        self.btn_play.clicked.connect(self.toggle_play)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.sliderMoved.connect(self._on_slider_moved)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setObjectName("mutedText")
        self.lbl_time.setStyleSheet("font-size: 11px; min-width: 78px;")

        self.btn_mute = QPushButton("🔊")
        self.btn_mute.setFixedWidth(30)
        self.btn_mute.setStyleSheet("padding: 2px 4px; font-size: 12px;")
        self.btn_mute.clicked.connect(self.toggle_mute)

        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(self.slider, 1)
        ctrl.addWidget(self.lbl_time)
        ctrl.addWidget(self.btn_mute)

        self.btn_sync: QPushButton | None = None
        if show_sync_btn:
            self.btn_sync = QPushButton("⇄")
            self.btn_sync.setFixedWidth(30)
            self.btn_sync.setStyleSheet("padding: 2px 4px; font-size: 12px;")
            self.btn_sync.setToolTip("同步对比播放 / Sync A/B playback")
            self.btn_sync.setVisible(False)
            self.btn_sync.clicked.connect(self.sync_clicked.emit)
            ctrl.addWidget(self.btn_sync)

        lay.addLayout(ctrl)

        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(1.0)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoOutput(self.video_widget)

        self.player.playbackStateChanged.connect(self._on_state_changed)
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.mediaStatusChanged.connect(self._on_media_status_changed)

    @property
    def current_path(self) -> str | None:
        return self._current_path

    def has_video(self) -> bool:
        return bool(self._current_path)

    def is_playing(self) -> bool:
        return self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def set_muted(self, muted: bool) -> None:
        self.audio_output.setMuted(muted)
        self.btn_mute.setText("🔇" if muted else "🔊")

    def set_fill_mode(self, mode: str) -> None:
        if mode == "fill":
            self.video_widget.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatioByExpanding)
        else:
            self.video_widget.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)

    def load_video(self, path: str, *, auto_play: bool = False) -> None:
        resolved = str(Path(path).resolve())
        self._current_path = resolved
        self.player.stop()
        self.slider.setRange(0, 0)
        self.lbl_time.setText("00:00 / 00:00")
        self._pause_on_first_frame = not auto_play
        self.player.setSource(QUrl.fromLocalFile(resolved))
        # Start decoding immediately so macOS AVFoundation renders frame 0 even when paused
        self.player.play()

    def play(self) -> None:
        self._pause_on_first_frame = False
        if self._current_path:
            if (
                self.player.duration() > 0
                and self.player.position() >= self.player.duration() - 50
            ):
                self.player.setPosition(0)
            self.player.play()

    def pause(self) -> None:
        self._pause_on_first_frame = False
        self.player.pause()

    def seek(self, pos_ms: int) -> None:
        self.player.setPosition(max(0, int(pos_ms)))

    def toggle_play(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def toggle_mute(self) -> None:
        self.set_muted(not self.audio_output.isMuted())

    def stop_and_clear(self) -> None:
        self._pause_on_first_frame = False
        self._current_path = None
        self.player.stop()
        self.player.setSource(QUrl())
        self.slider.setRange(0, 0)
        self.lbl_time.setText("00:00 / 00:00")
        self.btn_play.setText("▶")

    def _on_media_status_changed(self, status) -> None:
        if self._pause_on_first_frame and status in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        ):
            self._pause_on_first_frame = False
            self.player.pause()
            self.player.setPosition(0)
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            # Return to frame 0 instead of leaving a black screen at EOF on macOS AVFoundation
            self.player.pause()
            self.player.setPosition(0)

    def _on_state_changed(self, state) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.btn_play.setText("⏸" if playing else "▶")

    def _on_duration_changed(self, duration: int) -> None:
        self.slider.setRange(0, max(0, duration))
        self._update_time_label(self.player.position(), duration)

    def _on_position_changed(self, pos: int) -> None:
        if not self._seeking:
            self.slider.setValue(pos)
        self._update_time_label(pos, self.player.duration())

    def _on_slider_pressed(self) -> None:
        self._seeking = True

    def _on_slider_released(self) -> None:
        self._seeking = False
        self.player.setPosition(self.slider.value())

    def _on_slider_moved(self, val: int) -> None:
        self._update_time_label(val, self.player.duration())

    @staticmethod
    def _fmt_ms(ms: int) -> str:
        secs = max(0, ms // 1000)
        return f"{secs // 60:02d}:{secs % 60:02d}"

    def _update_time_label(self, pos: int, dur: int) -> None:
        self.lbl_time.setText(f"{self._fmt_ms(pos)} / {self._fmt_ms(dur)}")


class MainWindow(QMainWindow):
    remote_frame_signal = Signal(object)
    status_signal = Signal(str)
    file_progress_signal = Signal(int, str)
    file_done_signal = Signal(str)
    error_signal = Signal(str)
    live_stopped_signal = Signal()

    def __init__(self) -> None:
        super().__init__()
        saved_lang = str(QSettings("VisageWeave", "Desktop").value("lang", "zh"))
        self.lang = saved_lang if saved_lang in ("zh", "en") else "zh"
        self.setWindowTitle(tr(self.lang, "title"))
        icon_file = _resource_path("assets/icon/app_icon.png")
        if icon_file.is_file():
            self.setWindowIcon(QIcon(str(icon_file)))
        self.setMinimumSize(880, 580)
        self.resize(1160, 740)
        self._apply_system_theme()
        app_inst = QApplication.instance()
        if app_inst is not None:
            hints = app_inst.styleHints()
            if hasattr(hints, "colorSchemeChanged"):
                hints.colorSchemeChanged.connect(self._apply_system_theme)

        self.camera = SingleOwnerCamera()
        self.source_path: str | None = None
        self.source_paths: list[str] = []
        self.server_target_path: str | None = None
        self.local_target_path: str | None = None
        self._offline_cancel = False
        self._camera_ok = False
        self.latest_remote_bgr: np.ndarray | None = None
        self._rec_container: av.container.OutputContainer | None = None
        self._rec_stream = None
        self._rec_start_mono: float = 0.0
        self._rec_last_pts: int = -1
        self._rec_queue: _py_queue.Queue[tuple[np.ndarray, int] | None] | None = None
        self._rec_thread: threading.Thread | None = None
        self._active_job_id: str | None = None
        self._job_cancel_requested = False
        self._job_epoch = 0
        self._server_job_thread: threading.Thread | None = None
        self._offline_job_thread: threading.Thread | None = None
        self._live_active = False
        self._live_epoch = 0
        self._local_live_stop = threading.Event()
        self._local_live_source_dirty = threading.Event()
        self._local_live_thread: threading.Thread | None = None
        self._tuning_lock = threading.Lock()
        self._tuning_snapshot: tuple[ProcessorOptions, Literal["largest", "all"]] = (
            ProcessorOptions(),
            "largest",
        )
        self._big_pane = "program"
        self._media_fit_mode: Literal["fit", "fill"] = "fit"
        self.last_output_path: str | None = None
        self.vcam = VirtualCameraOutput()

        self.webrtc = DesktopWebRTCClient(
            camera=self.camera,
            on_remote_frame=lambda f: self.remote_frame_signal.emit(f),
            on_status=lambda s: self.status_signal.emit(s),
            on_error=lambda e: self.error_signal.emit(e),
            on_stopped=lambda: self.live_stopped_signal.emit(),
        )
        self.remote_frame_signal.connect(self._on_remote_frame)
        self.status_signal.connect(self._on_status)
        self.file_progress_signal.connect(self._on_file_progress)
        self.file_done_signal.connect(self._on_file_done)
        self.error_signal.connect(self._on_error)
        self.live_stopped_signal.connect(self._on_live_stopped)

        self._build_ui()
        self._load_settings()
        self._refresh_tuning_snapshot()
        self._setup_shortcuts()
        self.setAcceptDrops(True)

        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._refresh_local_preview)
        self._preview_timer.start(33)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        # 1. Top Compact Workbench Bar
        top_frame = QFrame()
        top_frame.setObjectName("panel")
        top_lay = QHBoxLayout(top_frame)
        top_lay.setContentsMargins(14, 9, 14, 9)
        top_lay.setSpacing(8)
        icon_file = _resource_path("assets/icon/app_icon.png")
        if icon_file.is_file():
            brand_icon = QLabel()
            brand_icon.setFixedSize(26, 26)
            brand_icon.setPixmap(
                QPixmap(str(icon_file)).scaled(
                    26, 26, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            )
            top_lay.addWidget(brand_icon)
        self.title_lbl = QLabel(tr(self.lang, "brand"))
        self.title_lbl.setStyleSheet("font-size: 16px; font-weight: 700;")
        top_lay.addWidget(self.title_lbl)
        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet("color: #94a3b8; font-size: 10px;")
        top_lay.addWidget(self._status_dot)
        top_lay.addSpacing(10)

        self.mode_group = QButtonGroup(self)
        self.btn_mode_live = QPushButton(tr(self.lang, "mode_live"))
        self.btn_mode_file = QPushButton(tr(self.lang, "mode_file"))
        self.btn_mode_local = QPushButton(tr(self.lang, "mode_local"))
        for idx, b in enumerate((self.btn_mode_live, self.btn_mode_file, self.btn_mode_local)):
            b.setCheckable(True)
            self.mode_group.addButton(b, idx)
            top_lay.addWidget(b)
        self.mode_group.idClicked.connect(self._switch_mode)
        self.btn_mode_live.setChecked(True)

        top_lay.addStretch()
        self.btn_conn_toggle = QPushButton(tr(self.lang, "conn_settings"))
        self.btn_conn_toggle.setCheckable(True)
        self.btn_conn_toggle.clicked.connect(self._open_settings_dialog)
        top_lay.addWidget(self.btn_conn_toggle)
        root_layout.addWidget(top_frame)

        # Integrated In-Window Right-Dock Settings Panel (replaces detached QDialog)
        settings_panel = QFrame()
        settings_panel.setObjectName("panel")
        dlg_outer = QVBoxLayout(settings_panel)
        dlg_outer.setContentsMargins(10, 10, 10, 10)
        dlg_outer.setSpacing(10)
        settings_hdr_row = QHBoxLayout()
        self._settings_panel_title = QLabel(f"<b>{tr(self.lang, 'conn_settings')}</b>")
        self._btn_settings_done = QPushButton("完成" if self.lang == "zh" else "Done")
        self._btn_settings_done.setObjectName("primary")
        self._btn_settings_done.clicked.connect(self._close_settings_and_save)
        settings_hdr_row.addWidget(self._settings_panel_title, 1)
        settings_hdr_row.addWidget(self._btn_settings_done)
        dlg_outer.addLayout(settings_hdr_row)
        dlg_scroll = QScrollArea()
        dlg_scroll.setWidgetResizable(True)
        dlg_scroll.setFrameShape(QFrame.Shape.NoFrame)
        dlg_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        dlg_body = QWidget()
        dlg_body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        dlg_body.setMinimumWidth(0)
        self._settings_lay = QVBoxLayout(dlg_body)
        self._settings_lay.setContentsMargins(0, 0, 4, 0)
        self._settings_lay.setSpacing(10)

        # Card 1: Server & Device Connection
        conn_card = QFrame()
        conn_card.setObjectName("settingsCard")
        conn_card.setMinimumWidth(0)
        conn_card_lay = QVBoxLayout(conn_card)
        conn_card_lay.setContentsMargins(12, 10, 12, 10)
        conn_card_lay.setSpacing(8)
        self._settings_conn_hdr = QLabel(f"<b>{'服务端与设备' if self.lang == 'zh' else 'Server & Devices'}</b>")
        conn_card_lay.addWidget(self._settings_conn_hdr)
        self.server_input = QLineEdit("http://127.0.0.1:8010")
        self.server_input.setMinimumWidth(0)
        self.token_input = QLineEdit("dev-local-token-change-me")
        self.token_input.setMinimumWidth(0)
        self.token_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.lbl_server_url = QLabel(tr(self.lang, "server_url"))
        self.lbl_api_token = QLabel(tr(self.lang, "api_token"))
        conn_card_lay.addWidget(self.lbl_server_url)
        conn_card_lay.addWidget(self.server_input)
        conn_card_lay.addWidget(self.lbl_api_token)
        conn_card_lay.addWidget(self.token_input)
        conn_btn_row = QHBoxLayout()
        conn_btn_row.setSpacing(8)
        self.btn_probe = QPushButton(tr(self.lang, "probe_btn"))
        self.btn_probe.clicked.connect(self._probe_server)
        self._btn_settings_rescan_cam = QPushButton(tr(self.lang, "rescan_cam"))
        self._btn_settings_rescan_cam.clicked.connect(self._rescan_cameras)
        conn_btn_row.addWidget(self.btn_probe, 1)
        conn_btn_row.addWidget(self._btn_settings_rescan_cam, 1)
        conn_card_lay.addLayout(conn_btn_row)
        self._settings_probe_lbl = QLabel("")
        self._settings_probe_lbl.setObjectName("mutedText")
        self._settings_probe_lbl.setWordWrap(True)
        conn_card_lay.addWidget(self._settings_probe_lbl)
        self._settings_lay.addWidget(conn_card)

        # Card 2: Quality & Engine (populated by _build_live_controls)
        self._engine_card = QFrame()
        self._engine_card.setObjectName("settingsCard")
        self._engine_card_lay = QVBoxLayout(self._engine_card)
        self._engine_card_lay.setContentsMargins(14, 12, 14, 12)
        self._engine_card_lay.setSpacing(8)
        self._settings_lay.addWidget(self._engine_card)

        # Card 3: Processor Tuning (internal optimal defaults kept hidden)
        self._tuning_card = QFrame()
        self._tuning_card.setObjectName("settingsCard")
        self._tuning_card_lay = QVBoxLayout(self._tuning_card)
        self._tuning_card_lay.setContentsMargins(14, 12, 14, 12)
        self._tuning_card_lay.setSpacing(8)
        self._tuning_card.setVisible(False)
        self._settings_lay.addWidget(self._tuning_card)

        # Card 4: Consent & Privacy
        self._consent_card = QFrame()
        self._consent_card.setObjectName("settingsCard")
        self._consent_card_lay = QVBoxLayout(self._consent_card)
        self._consent_card_lay.setContentsMargins(14, 12, 14, 12)
        self._consent_card_lay.setSpacing(6)
        self._settings_lay.addWidget(self._consent_card)

        dlg_scroll.setWidget(dlg_body)
        dlg_outer.addWidget(dlg_scroll, 1)

        # 2. Main Splitter: Media Stage (Left) + Context Dock (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Media Stage (WeChat-style A/B Big-Small PiP + OBS Studio Preview/Program headers)
        stage_frame = QFrame()
        stage_frame.setObjectName("panel")
        stage_lay = QVBoxLayout(stage_frame)
        self.stage_grid = QGridLayout()
        self.stage_grid.setContentsMargins(0, 0, 0, 0)

        # Pane A: Preview / Input
        self.preview_box = QFrame()
        self.preview_box.setObjectName("panel")
        preview_col = QVBoxLayout(self.preview_box)
        preview_col.setContentsMargins(4, 4, 4, 4)
        preview_col.setSpacing(4)
        preview_hdr_row = QHBoxLayout()
        self.preview_hdr_lbl = QLabel(tr(self.lang, "preview_hdr"))
        self.preview_hdr_lbl.setObjectName("previewHdr")
        self.btn_fit_mode = QPushButton("适应" if self.lang == "zh" else "Fit")
        self.btn_fit_mode.setStyleSheet("padding: 2px 8px; font-size: 11px; border-radius: 4px;")
        self.btn_fit_mode.clicked.connect(self._toggle_media_fit_mode)
        preview_hdr_row.addWidget(self.preview_hdr_lbl, 1)
        preview_hdr_row.addWidget(self.btn_fit_mode)
        self.local_lbl = AspectFitLabel(tr(self.lang, "stage_local_empty"))
        self.local_lbl.setObjectName("stageBox")
        self.local_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.local_lbl.setMinimumSize(140, 120)
        self.local_stage_stack = QStackedWidget()
        self.local_stage_stack.addWidget(self.local_lbl)
        self.local_video_player: InlineVideoPlayer | None = None
        if _HAS_QT_MULTIMEDIA:
            self.local_video_player = InlineVideoPlayer(show_sync_btn=False)
            self.local_stage_stack.addWidget(self.local_video_player)
        preview_col.addLayout(preview_hdr_row)
        preview_col.addWidget(self.local_stage_stack, 1)

        # Pane B: Program / Output
        self.program_box = QFrame()
        self.program_box.setObjectName("panel")
        program_col = QVBoxLayout(self.program_box)
        program_col.setContentsMargins(4, 4, 4, 4)
        program_col.setSpacing(4)
        prog_hdr_row = QHBoxLayout()
        self.program_hdr_lbl = QLabel(tr(self.lang, "program_hdr"))
        self.program_hdr_lbl.setObjectName("programHdr")
        self.program_badge_lbl = QLabel(tr(self.lang, "badge_idle"))
        self.program_badge_lbl.setObjectName("programBadge")
        prog_hdr_row.addWidget(self.program_hdr_lbl, 1)
        prog_hdr_row.addWidget(self.program_badge_lbl)
        self.remote_lbl = AspectFitLabel(tr(self.lang, "stage_remote_empty"))
        self.remote_lbl.setObjectName("stageBox")
        self.remote_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.remote_lbl.setMinimumSize(140, 120)
        self.remote_stage_stack = QStackedWidget()
        self.remote_stage_stack.addWidget(self.remote_lbl)
        self.remote_video_player: InlineVideoPlayer | None = None
        if _HAS_QT_MULTIMEDIA:
            self.remote_video_player = InlineVideoPlayer(show_sync_btn=True)
            self.remote_video_player.sync_clicked.connect(self._toggle_sync_video_playback)
            self.remote_stage_stack.addWidget(self.remote_video_player)
        program_col.addLayout(prog_hdr_row)
        program_col.addWidget(self.remote_stage_stack, 1)

        self.preview_box.mousePressEvent = lambda _ev: self._on_pane_clicked("preview")  # type: ignore[method-assign]
        self.program_box.mousePressEvent = lambda _ev: self._on_pane_clicked("program")  # type: ignore[method-assign]
        self._apply_pip_layout()
        stage_lay.addLayout(self.stage_grid, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        stage_lay.addWidget(self.progress_bar)

        status_row = QHBoxLayout()
        self.status_lbl = QLabel(tr(self.lang, "status_ready"))
        self.btn_open_output = QPushButton(tr(self.lang, "open_output_btn"))
        self.btn_open_output.setVisible(False)
        self.btn_open_output.clicked.connect(self._open_last_output)
        status_row.addWidget(self.status_lbl, 1)
        status_row.addWidget(self.btn_open_output)
        stage_lay.addLayout(status_row)
        splitter.addWidget(stage_frame)

        # Context Dock
        dock_frame = QFrame()
        dock_frame.setObjectName("panel")
        dock_frame.setMinimumWidth(0)
        self._dock_lay = QVBoxLayout(dock_frame)
        self._dock_lay.setSpacing(12)

        # Shared "Face to Swap In" Card
        self._source_card = QWidget()
        source_card_lay = QVBoxLayout(self._source_card)
        source_card_lay.setContentsMargins(0, 0, 0, 0)
        source_card_lay.setSpacing(8)
        self.lbl_source_title = QLabel(f"<b>{tr(self.lang, 'source_title')}</b>")
        source_card_lay.addWidget(self.lbl_source_title)
        src_row = QHBoxLayout()
        self.src_thumb = AspectFitLabel(tr(self.lang, "src_thumb_empty"))
        self.src_thumb.setFixedSize(56, 56)
        self.src_thumb.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.src_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.src_thumb.setObjectName("srcThumb")
        self.src_lbl = QLabel(tr(self.lang, "src_none"))
        self.src_lbl.setObjectName("mutedText")
        src_row.addWidget(self.src_thumb)
        src_row.addWidget(self.src_lbl, 1)
        source_card_lay.addLayout(src_row)
        src_btns = QHBoxLayout()
        self.btn_src = QPushButton(tr(self.lang, "pick_source"))
        self.btn_src.clicked.connect(self._select_source)
        self.btn_demo = QPushButton(tr(self.lang, "load_demo"))
        self.btn_demo.clicked.connect(lambda _=False: self._open_preset_gallery_dialog("source"))
        src_btns.addWidget(self.btn_src, 1)
        src_btns.addWidget(self.btn_demo)
        source_card_lay.addLayout(src_btns)
        self._tgt_demo_btns: list[QPushButton] = []
        self._tgt_thumbs: dict[str, AspectFitLabel] = {}

        self._preset_sources: list[Path] = []
        self._preset_targets: list[Path] = []
        preset_dir = _resource_path("assets/presets")
        if preset_dir.is_dir():
            all_presets = [
                p.resolve()
                for p in sorted(preset_dir.iterdir())
                if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            ]
            self._preset_sources = list(all_presets)
            self._preset_targets = sorted(
                all_presets,
                key=lambda p: (0 if p.name.startswith("target") else 1, p.name),
            )

        # Mode-Specific Controls Stack (Live controls OR File Step 1: Original Media)
        self.ctrl_stack = QStackedWidget()
        self.ctrl_stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.ctrl_stack.addWidget(self._build_live_controls())
        self.ctrl_stack.addWidget(self._build_file_controls(is_local=False))
        self.ctrl_stack.addWidget(self._build_file_controls(is_local=True))

        # File-mode primary action buttons (sit cleanly below Step 1 + Step 2)
        self._file_actions_box = QWidget()
        fa_lay = QVBoxLayout(self._file_actions_box)
        fa_lay.setContentsMargins(0, 4, 0, 0)
        fa_lay.setSpacing(8)
        self.btn_run_file = QPushButton(tr(self.lang, "run_server"))
        self.btn_run_file.setObjectName("primary")
        self.btn_run_file.clicked.connect(self._on_run_active_file_mode)
        self.btn_cancel_file = QPushButton(tr(self.lang, "cancel_server"))
        self.btn_cancel_file.clicked.connect(self._on_cancel_active_file_mode)
        self.btn_cancel_file.setEnabled(False)
        fa_lay.addWidget(self.btn_run_file)
        fa_lay.addWidget(self.btn_cancel_file)
        self._server_file_widgets = (
            self._server_file_widgets[0],
            self._server_file_widgets[1],
            self._server_file_widgets[2],
            self.btn_run_file,
            self.btn_cancel_file,
        )
        self._local_file_widgets = (
            self._local_file_widgets[0],
            self._local_file_widgets[1],
            self._local_file_widgets[2],
            self.btn_run_file,
            self.btn_cancel_file,
        )

        self._dock_lay.addWidget(self.ctrl_stack)
        self._dock_lay.addWidget(self._source_card)
        self._dock_lay.addWidget(self._file_actions_box)
        self._dock_lay.addStretch(1)

        # Composable Processor Tuning (stored inside Settings Dialog Card 3)
        self.proc_title_lbl = QLabel(f"<b>{tr(self.lang, 'proc_title')}</b>")
        self._tuning_card_lay.addWidget(self.proc_title_lbl)
        enh_row = QHBoxLayout()
        self.enh_lbl = QLabel(f"{tr(self.lang, 'enhance_lbl')}: 35%")
        self.enhance_slider = QSlider(Qt.Orientation.Horizontal)
        self.enhance_slider.setRange(0, 100)
        self.enhance_slider.setValue(35)
        self.enhance_slider.valueChanged.connect(
            lambda v: self.enh_lbl.setText(f"{tr(self.lang, 'enhance_lbl')}: {v}%")
        )
        enh_row.addWidget(self.enh_lbl)
        enh_row.addWidget(self.enhance_slider, 1)

        op_row = QHBoxLayout()
        self.op_lbl = QLabel(f"{tr(self.lang, 'opacity_lbl')}: 100%")
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(10, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(
            lambda v: self.op_lbl.setText(f"{tr(self.lang, 'opacity_lbl')}: {v}%")
        )
        op_row.addWidget(self.op_lbl)
        op_row.addWidget(self.opacity_slider, 1)

        self.color_match_chk = QCheckBox(tr(self.lang, "color_match_chk"))
        self.color_match_chk.setChecked(True)
        self.mouth_mask_chk = QCheckBox(tr(self.lang, "mouth_mask_chk"))
        self.mouth_mask_chk.setChecked(False)
        self.many_faces_chk = QCheckBox(tr(self.lang, "many_faces_chk"))
        self.many_faces_chk.setChecked(False)
        self.use_occluder_chk = QCheckBox(
            "遮挡修复 XSeg（关闭可提速 2x）" if self.lang == "zh" else "Occlusion Fix XSeg (Off = 2x FPS)"
        )
        self.use_occluder_chk.setChecked(True)
        det_row = QHBoxLayout()
        self.det_lbl = QLabel("检测间隔 (帧):" if self.lang == "zh" else "Detect Interval:")
        self.detect_interval_combo = QComboBox()
        for val, label_zh, label_en in (
            (1, "1 (每帧·高精度·推荐)", "1 (Every frame · Recommended)"),
            (2, "2 (隔帧·均衡)", "2 (Balanced)"),
            (3, "3 (3帧·高帧率)", "3 (Fast)"),
            (4, "4 (4帧·极致流畅)", "4 (Max FPS)"),
        ):
            self.detect_interval_combo.addItem(label_zh if self.lang == "zh" else label_en, val)
        self.detect_interval_combo.setCurrentIndex(0)
        det_row.addWidget(self.det_lbl)
        det_row.addWidget(self.detect_interval_combo, 1)

        cm_row = QHBoxLayout()
        self.cm_lbl = QLabel("色彩模式:" if self.lang == "zh" else "Color Mode:")
        self.color_mode_combo = QComboBox()
        for val, lbl_zh, lbl_en in (
            ("lab", "LAB (均衡)", "LAB (Balanced)"),
            ("reinhard", "Reinhard (强跟随)", "Reinhard (Strong)"),
            ("hist", "Hist (分位对比)", "Hist (Contrast)"),
        ):
            self.color_mode_combo.addItem(lbl_zh if self.lang == "zh" else lbl_en, val)
        cm_row.addWidget(self.cm_lbl)
        cm_row.addWidget(self.color_mode_combo, 1)

        blur_row = QHBoxLayout()
        self.blur_lbl = QLabel("遮罩羽化: 30%" if self.lang == "zh" else "Mask Blur: 30%")
        self.mask_blur_slider = QSlider(Qt.Orientation.Horizontal)
        self.mask_blur_slider.setRange(10, 80)
        self.mask_blur_slider.setValue(30)
        self.mask_blur_slider.valueChanged.connect(
            lambda v: self.blur_lbl.setText(f"{'遮罩羽化' if self.lang == 'zh' else 'Mask Blur'}: {v}%")
        )
        blur_row.addWidget(self.blur_lbl)
        blur_row.addWidget(self.mask_blur_slider, 1)

        scale_row = QHBoxLayout()
        self.scale_lbl = QLabel("脸型缩放: 100%" if self.lang == "zh" else "Face Scale: 100%")
        self.face_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.face_scale_slider.setRange(92, 108)
        self.face_scale_slider.setValue(100)
        self.face_scale_slider.valueChanged.connect(
            lambda v: self.scale_lbl.setText(f"{'脸型缩放' if self.lang == 'zh' else 'Face Scale'}: {v}%")
        )
        scale_row.addWidget(self.scale_lbl)
        scale_row.addWidget(self.face_scale_slider, 1)

        self._slider_debounce = QTimer(self)
        self._slider_debounce.setSingleShot(True)
        self._slider_debounce.setInterval(120)
        self._slider_debounce.timeout.connect(self._on_tuning_changed)
        for sld in (self.enhance_slider, self.opacity_slider, self.mask_blur_slider, self.face_scale_slider):
            sld.sliderReleased.connect(self._on_tuning_changed)
            sld.valueChanged.connect(lambda _=0: self._slider_debounce.start())
        self.color_match_chk.toggled.connect(self._on_tuning_changed)
        self.mouth_mask_chk.toggled.connect(self._on_tuning_changed)
        self.many_faces_chk.toggled.connect(self._on_tuning_changed)
        self.use_occluder_chk.toggled.connect(self._on_tuning_changed)
        self.detect_interval_combo.currentIndexChanged.connect(self._on_tuning_changed)
        self.color_mode_combo.currentIndexChanged.connect(self._on_tuning_changed)
        # Surface frequent creative toggles directly inside the main right dock
        quick_opts_box = QFrame()
        quick_opts_box.setObjectName("settingsCard")
        quick_opts_lay = QVBoxLayout(quick_opts_box)
        quick_opts_lay.setContentsMargins(10, 8, 10, 8)
        quick_opts_lay.setSpacing(6)
        quick_opts_lay.addWidget(self.mouth_mask_chk)
        quick_opts_lay.addWidget(self.many_faces_chk)
        self._dock_lay.insertWidget(2, quick_opts_box)
        # Hide non-essential internal algorithm knobs so users always get verified optimal defaults
        for _w in (
            self.enh_lbl,
            self.enhance_slider,
            self.op_lbl,
            self.opacity_slider,
            self.color_match_chk,
            self.use_occluder_chk,
            self.det_lbl,
            self.detect_interval_combo,
            self.cm_lbl,
            self.color_mode_combo,
            self.blur_lbl,
            self.mask_blur_slider,
            self.scale_lbl,
            self.face_scale_slider,
        ):
            _w.setVisible(False)

        # Consent & Language inside Settings Card 4
        self.lbl_consent_title = QLabel(f"<b>{tr(self.lang, 'consent_title')}</b>")
        self._consent_card_lay.addWidget(self.lbl_consent_title)
        self.rights_chk = QCheckBox(tr(self.lang, "rights_chk"))
        self.consent_chk = QCheckBox(tr(self.lang, "consent_chk"))
        self._consent_card_lay.addWidget(self.rights_chk)
        self._consent_card_lay.addWidget(self.consent_chk)
        lang_row = QHBoxLayout()
        self._settings_lang_lbl = QLabel("界面语言:" if self.lang == "zh" else "Language:")
        self.btn_lang = QPushButton(tr(self.lang, "lang_btn"))
        self.btn_lang.clicked.connect(self._toggle_language)
        lang_row.addWidget(self._settings_lang_lbl, 1)
        lang_row.addWidget(self.btn_lang)
        self._consent_card_lay.addLayout(lang_row)
        self._settings_lay.addStretch()

        dock_scroll = QScrollArea()
        dock_scroll.setWidgetResizable(True)
        dock_scroll.setFrameShape(QFrame.Shape.NoFrame)
        dock_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        dock_scroll.setWidget(dock_frame)

        self._right_stack = QStackedWidget()
        self._right_stack.setMinimumWidth(340)
        self._right_stack.setMaximumWidth(480)
        self._right_stack.addWidget(dock_scroll)
        self._right_stack.addWidget(settings_panel)

        splitter.addWidget(self._right_stack)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(root)
        self.setMinimumSize(780, 520)
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(
                max(780, min(1280, int(avail.width() * 0.90))),
                max(520, min(820, int(avail.height() * 0.88))),
            )
        self._camera_ok = self.cam_combo.currentData() is not None
        self.btn_mode_live.setVisible(self._camera_ok)
        if not self._camera_ok:
            self.btn_mode_file.setChecked(True)
            self._switch_mode(1)
        self._refresh_local_models_state()
        self._load_default_presets()

    def _build_live_controls(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 6, 0, 0)
        self.lbl_live_title = QLabel(f"<b>{tr(self.lang, 'live_ctrl_title')}</b>")
        lay.addWidget(self.lbl_live_title)

        self.cam_combo = QComboBox()
        cams = enumerate_cameras()
        if cams:
            for dev in cams:
                self.cam_combo.addItem(dev.name, dev.index)
        else:
            self.cam_combo.addItem(tr(self.lang, "no_cam_item"), None)
        self.cam_combo.currentIndexChanged.connect(self._on_cam_combo_changed)
        lay.addWidget(self.cam_combo)

        self.quality_combo = QComboBox()
        for q_key, q_label in (
            ("360p15", "360p · 15 FPS"),
            ("480p15", "480p · 15 FPS"),
            ("480p30", "480p · 30 FPS"),
            ("720p24", "720p · 24 FPS"),
            ("720p30", "720p · 30 FPS"),
            ("720p60", "720p · 60 FPS"),
        ):
            self.quality_combo.addItem(q_label, q_key)
        self.quality_combo.setCurrentIndex(2)
        self.quality_combo.setMinimumWidth(0)
        self.quality_combo.currentIndexChanged.connect(self._on_quality_changed)
        self._quality_lbl = QLabel(f"<b>{'实时画质与引擎' if self.lang == 'zh' else 'Live Quality & Engine'}</b>")
        self._engine_card_lay.addWidget(self._quality_lbl)
        self._engine_card_lay.addWidget(self.quality_combo)

        self.local_direct_chk = QCheckBox(
            "本机直连 GPU（零压缩高帧率）"
            if self.lang == "zh"
            else "Local Direct GPU (Zero Compression)"
        )
        self.local_direct_chk.setChecked(True)
        self._engine_card_lay.addWidget(self.local_direct_chk)

        self._models_dir_lbl = QLabel("本机模型目录（可选）:" if self.lang == "zh" else "Local Models Dir (Optional):")
        self._models_dir_lbl.setWordWrap(True)
        self._engine_card_lay.addWidget(self._models_dir_lbl)
        models_row = QHBoxLayout()
        self.models_dir_input = QLineEdit()
        self.models_dir_input.setMinimumWidth(0)
        self.models_dir_input.setPlaceholderText(
            "留空自动探测"
            if self.lang == "zh"
            else "Auto-detect if empty"
        )
        self.models_dir_input.editingFinished.connect(self._on_models_dir_changed)
        self.btn_browse_models = QPushButton("选择…" if self.lang == "zh" else "Browse…")
        self.btn_browse_models.clicked.connect(self._browse_models_dir)
        models_row.addWidget(self.models_dir_input, 1)
        models_row.addWidget(self.btn_browse_models)
        self._engine_card_lay.addLayout(models_row)
        self._models_status_lbl = QLabel("")
        self._models_status_lbl.setWordWrap(True)
        self._models_status_lbl.setObjectName("mutedText")
        self._engine_card_lay.addWidget(self._models_status_lbl)

        cam_row = QHBoxLayout()
        self.btn_cam = QPushButton(tr(self.lang, "open_cam"))
        self.btn_cam.clicked.connect(self._open_camera)
        self.btn_rescan = QPushButton(tr(self.lang, "rescan_cam"))
        self.btn_rescan.clicked.connect(self._rescan_cameras)
        cam_row.addWidget(self.btn_cam)
        cam_row.addWidget(self.btn_rescan)
        lay.addLayout(cam_row)

        self._live_paused = False
        self.btn_start_live = QPushButton(tr(self.lang, "start_live"))
        self.btn_start_live.setObjectName("primary")
        self.btn_start_live.clicked.connect(self._start_live)
        live_sub_row = QHBoxLayout()
        self.btn_pause_live = QPushButton("暂停画面" if self.lang == "zh" else "Pause")
        self.btn_pause_live.clicked.connect(self._toggle_pause_live)
        self.btn_stop_live = QPushButton(tr(self.lang, "stop_live"))
        self.btn_stop_live.clicked.connect(self._stop_live)
        live_sub_row.addWidget(self.btn_pause_live)
        live_sub_row.addWidget(self.btn_stop_live)
        self.btn_rec = QPushButton(tr(self.lang, "start_rec"))
        self.btn_rec.clicked.connect(self._toggle_recording)
        self.btn_vcam = QPushButton(tr(self.lang, "vcam_start"))
        self.btn_vcam.setCheckable(True)
        self.btn_vcam.clicked.connect(self._toggle_vcam)
        lay.addWidget(self.btn_start_live)
        lay.addLayout(live_sub_row)
        lay.addWidget(self.btn_rec)
        lay.addWidget(self.btn_vcam)
        return w

    def _build_file_controls(self, *, is_local: bool) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        title_key = "file_title_local" if is_local else "file_title_server"
        title_lbl = QLabel(f"<b>{tr(self.lang, title_key)}</b>")
        lay.addWidget(title_lbl)

        tgt_row = QHBoxLayout()
        tgt_thumb = AspectFitLabel(tr(self.lang, "src_thumb_empty"))
        tgt_thumb.setFixedSize(56, 56)
        tgt_thumb.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        tgt_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tgt_thumb.setObjectName("srcThumb")
        self._tgt_thumbs["local" if is_local else "server"] = tgt_thumb
        lbl_tgt = QLabel(tr(self.lang, "tgt_none"))
        lbl_tgt.setObjectName("mutedText")
        tgt_row.addWidget(tgt_thumb)
        tgt_row.addWidget(lbl_tgt, 1)
        lay.addLayout(tgt_row)

        tgt_btns = QHBoxLayout()
        btn_tgt = QPushButton(tr(self.lang, "pick_target"))
        btn_tgt.clicked.connect(
            lambda _=False, lab=lbl_tgt, local=is_local: self._select_target(lab, "local" if local else "server")
        )
        btn_tgt_demo = QPushButton(tr(self.lang, "load_demo"))
        btn_tgt_demo.clicked.connect(lambda _=False: self._open_preset_gallery_dialog("target"))
        self._tgt_demo_btns.append(btn_tgt_demo)
        tgt_btns.addWidget(btn_tgt, 1)
        tgt_btns.addWidget(btn_tgt_demo)
        lay.addLayout(tgt_btns)

        placeholder_btn = QPushButton()
        if is_local:
            self._local_file_widgets = (title_lbl, lbl_tgt, btn_tgt, placeholder_btn, placeholder_btn)
        else:
            self._server_file_widgets = (title_lbl, lbl_tgt, btn_tgt, placeholder_btn, placeholder_btn)
        return w

    def _on_run_active_file_mode(self) -> None:
        if self.ctrl_stack.currentIndex() == 2:
            self._run_offline()
        else:
            self._run_server_file_job()

    def _on_cancel_active_file_mode(self) -> None:
        if self._offline_job_thread is not None and self._offline_job_thread.is_alive():
            self._cancel_offline()
        if self._active_job_id or (self._server_job_thread is not None and self._server_job_thread.is_alive()):
            self._cancel_server_file_job()

    @staticmethod
    def _load_media_preview_bgr(path: str) -> np.ndarray | None:
        """Load BGR preview frame for either an image or a video (first frame, rotation-aware)."""
        p = Path(path)
        if not p.is_file():
            return None
        ext = p.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            return cv2.imread(str(p))
        if ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v"):
            try:
                with av.open(str(p)) as container:
                    if container.streams.video:
                        vstream = container.streams.video[0]
                        raw_rot = vstream.metadata.get("rotate") or vstream.metadata.get("ROTATE")
                        rotation = 0
                        if raw_rot is not None:
                            try:
                                rotation = int(float(raw_rot)) % 360
                            except (TypeError, ValueError):
                                rotation = 0
                        if rotation == 0:
                            for sd in getattr(vstream, "side_data", ()) or ():
                                if "DISPLAYMATRIX" in str(getattr(sd, "type", "")).upper():
                                    rot_val = getattr(sd, "rotation", None)
                                    if rot_val is not None:
                                        rotation = round(float(rot_val)) % 360
                                        break
                        for frame in container.decode(video=0):
                            bgr = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
                            if rotation == 90:
                                bgr = np.asarray(cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), dtype=np.uint8)
                            elif rotation == 180:
                                bgr = np.asarray(cv2.rotate(bgr, cv2.ROTATE_180), dtype=np.uint8)
                            elif rotation == 270:
                                bgr = np.asarray(
                                    cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), dtype=np.uint8
                                )
                            return bgr
            except (av.FFmpegError, OSError, RuntimeError, ValueError):
                pass
            cap = cv2.VideoCapture(str(p))
            try:
                ok, frame = cap.read()
                if ok and frame is not None:
                    return np.asarray(frame, dtype=np.uint8)
            finally:
                cap.release()
        return None

    def _set_target_thumb(self, slot: str, path: str) -> None:
        thumb = self._tgt_thumbs.get(slot)
        if thumb is None:
            return
        ext = Path(path).suffix.lower()
        img = self._load_media_preview_bgr(path)
        if img is not None:
            thumb.setPixmap(_bgr_to_qpixmap_raw(img))
            return
        thumb.clear()
        thumb.setText("▶" if ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v") else tr(self.lang, "src_thumb_empty"))

    @staticmethod
    def _default_save_path(filename: str) -> str:
        dl = Path.home() / "Downloads"
        base_dir = dl if dl.is_dir() else Path.home()
        p = Path(filename)
        ts = time.strftime("%Y%m%d_%H%M%S")
        return str(base_dir / f"{p.stem}_{ts}{p.suffix}")

    def _setup_shortcuts(self) -> None:
        act_src = QAction(self)
        act_src.setShortcut(QKeySequence("Ctrl+O"))
        act_src.triggered.connect(self._select_source)
        self.addAction(act_src)

        act_settings = QAction(self)
        act_settings.setShortcut(QKeySequence("Ctrl+,"))
        act_settings.triggered.connect(self._open_settings_dialog)
        self.addAction(act_settings)

        act_close = QAction(self)
        act_close.setShortcut(QKeySequence("Ctrl+W"))
        act_close.triggered.connect(self.close)
        self.addAction(act_close)

    def _toggle_language(self) -> None:
        self.lang = "en" if self.lang == "zh" else "zh"
        self.setWindowTitle(tr(self.lang, "title"))
        self.title_lbl.setText(tr(self.lang, "brand"))
        self.btn_lang.setText(tr(self.lang, "lang_btn"))
        self._settings_lang_lbl.setText("界面语言:" if self.lang == "zh" else "Language:")
        self.btn_mode_live.setText(tr(self.lang, "mode_live"))
        self.btn_mode_file.setText(tr(self.lang, "mode_file"))
        self.btn_mode_local.setText(tr(self.lang, "mode_local"))
        self.btn_conn_toggle.setText(tr(self.lang, "conn_settings"))
        self.lbl_server_url.setText(tr(self.lang, "server_url"))
        self.lbl_api_token.setText(tr(self.lang, "api_token"))
        self.btn_probe.setText(tr(self.lang, "probe_btn"))
        is_live_mode = self.ctrl_stack.currentIndex() == 0
        self.lbl_source_title.setText(f"<b>{tr(self.lang, 'source_title_live' if is_live_mode else 'source_title')}</b>")
        self.preview_hdr_lbl.setText(tr(self.lang, "preview_hdr_live" if is_live_mode else "preview_hdr"))
        self.program_hdr_lbl.setText(tr(self.lang, "program_hdr_live" if is_live_mode else "program_hdr"))
        if not self.source_path:
            self.src_thumb.setText(tr(self.lang, "src_thumb_empty"))
            self.src_lbl.setText(tr(self.lang, "src_none"))
        else:
            suffix = f" (+{len(self.source_paths) - 1})" if len(self.source_paths) > 1 else ""
            self.src_lbl.setText(tr(self.lang, "src_selected", name=Path(self.source_path).name) + suffix)
        self.btn_src.setText(tr(self.lang, "pick_source"))
        self.btn_demo.setText(tr(self.lang, "load_demo"))
        for b in self._tgt_demo_btns:
            b.setText(tr(self.lang, "load_demo"))
        self.lbl_live_title.setText(f"<b>{tr(self.lang, 'live_ctrl_title')}</b>")
        self.btn_cam.setText(tr(self.lang, "open_cam"))
        self.btn_rescan.setText(tr(self.lang, "rescan_cam"))
        self.btn_start_live.setText(tr(self.lang, "start_live"))
        self.btn_stop_live.setText(tr(self.lang, "stop_live"))
        self.btn_rec.setText(tr(self.lang, "stop_rec" if self._rec_container is not None else "start_rec"))
        for is_local, widgets in ((False, self._server_file_widgets), (True, self._local_file_widgets)):
            t_lbl, tgt_lbl, tgt_btn, _run_btn, _cancel_btn = widgets
            t_lbl.setText(f"<b>{tr(self.lang, 'file_title_local' if is_local else 'file_title_server')}</b>")
            tgt_btn.setText(tr(self.lang, "pick_target"))
            cur_tgt = self.local_target_path if is_local else self.server_target_path
            if not cur_tgt:
                tgt_lbl.setText(tr(self.lang, "tgt_none"))
            else:
                tgt_lbl.setText(tr(self.lang, "src_selected", name=Path(cur_tgt).name))
        is_local_tab = self.ctrl_stack.currentIndex() == 2
        self.btn_run_file.setText(tr(self.lang, "run_local" if is_local_tab else "run_server"))
        self.btn_cancel_file.setText(tr(self.lang, "cancel_local" if is_local_tab else "cancel_server"))
        self.lbl_consent_title.setText(f"<b>{tr(self.lang, 'consent_title')}</b>")
        self.rights_chk.setText(tr(self.lang, "rights_chk"))
        self.consent_chk.setText(tr(self.lang, "consent_chk"))
        self.proc_title_lbl.setText(f"<b>{tr(self.lang, 'proc_title')}</b>")
        self.enh_lbl.setText(f"{tr(self.lang, 'enhance_lbl')}: {self.enhance_slider.value()}%")
        self.op_lbl.setText(f"{tr(self.lang, 'opacity_lbl')}: {self.opacity_slider.value()}%")
        self.color_match_chk.setText(tr(self.lang, "color_match_chk"))
        self.mouth_mask_chk.setText(tr(self.lang, "mouth_mask_chk"))
        self.many_faces_chk.setText(tr(self.lang, "many_faces_chk"))
        self.use_occluder_chk.setText(
            "遮挡修复 XSeg（关闭可提速 2x）" if self.lang == "zh" else "Occlusion Fix XSeg (Off = 2x FPS)"
        )
        self.local_direct_chk.setText(
            "本机直连 GPU（零压缩高帧率）"
            if self.lang == "zh"
            else "Local Direct GPU (Zero Compression)"
        )
        self.det_lbl.setText("检测间隔 (帧):" if self.lang == "zh" else "Detect Interval:")
        det_labels: tuple[str, ...] = (
            ("1 (每帧·高精度·推荐)", "2 (隔帧·均衡)", "3 (3帧·高帧率)", "4 (4帧·极致流畅)")
            if self.lang == "zh"
            else ("1 (Every frame · Recommended)", "2 (Balanced)", "3 (Fast)", "4 (Max FPS)")
        )
        for idx, text in enumerate(det_labels):
            if idx < self.detect_interval_combo.count():
                self.detect_interval_combo.setItemText(idx, text)
        self.cm_lbl.setText("色彩模式:" if self.lang == "zh" else "Color Mode:")
        self._settings_panel_title.setText(f"<b>{tr(self.lang, 'conn_settings')}</b>")
        self._btn_settings_done.setText("完成" if self.lang == "zh" else "Done")
        self._settings_conn_hdr.setText(f"<b>{'服务端与设备' if self.lang == 'zh' else 'Server & Devices'}</b>")
        self._btn_settings_rescan_cam.setText(tr(self.lang, "rescan_cam"))
        self._quality_lbl.setText(f"<b>{'实时画质与引擎' if self.lang == 'zh' else 'Live Quality & Engine'}</b>")
        cm_labels: tuple[str, ...] = (
            ("LAB (均衡)", "Reinhard (强跟随)", "Hist (分位对比)")
            if self.lang == "zh"
            else ("LAB (Balanced)", "Reinhard (Adaptive)", "Hist (Quantile)")
        )
        for idx, text in enumerate(cm_labels):
            if idx < self.color_mode_combo.count():
                self.color_mode_combo.setItemText(idx, text)
        self.blur_lbl.setText(
            f"{'遮罩羽化' if self.lang == 'zh' else 'Mask Blur'}: {self.mask_blur_slider.value()}%"
        )
        self.scale_lbl.setText(
            f"{'脸型缩放' if self.lang == 'zh' else 'Face Scale'}: {self.face_scale_slider.value()}%"
        )
        self.btn_vcam.setText(tr(self.lang, "vcam_stop" if self.vcam.active else "vcam_start"))
        if hasattr(self, "btn_pause_live"):
            if self.lang == "zh":
                self.btn_pause_live.setText("恢复画面" if self._live_paused else "暂停画面")
            else:
                self.btn_pause_live.setText("Resume" if self._live_paused else "Pause")
        self.btn_open_output.setText(tr(self.lang, "open_output_btn"))
        if self.ctrl_stack.currentIndex() != 0:
            if not self.local_lbl.has_image():
                self.local_lbl.setText(tr(self.lang, "stage_file_hint"))
            if not self.remote_lbl.has_image():
                self.remote_lbl.setText(tr(self.lang, "stage_remote_empty"))
        elif self.latest_remote_bgr is None:
            if not self.local_lbl.has_image():
                self.local_lbl.setText(tr(self.lang, "stage_local_empty"))
            if not self.remote_lbl.has_image():
                self.remote_lbl.setText(tr(self.lang, "stage_remote_empty"))
        self._update_program_badge()
        self._update_fit_mode_button()
        self._settings_probe_lbl.setText("")
        self._models_dir_lbl.setText(
            "本机模型目录（可选 · 离线/直连模式）:" if self.lang == "zh" else "Local Models Directory (Optional):"
        )
        self.models_dir_input.setPlaceholderText(
            "留空自动探测（无本机模型时仅启用服务端模式）"
            if self.lang == "zh"
            else "Auto-detect (Server-only mode if no local models)"
        )
        self.btn_browse_models.setText("选择目录…" if self.lang == "zh" else "Browse…")
        self._refresh_local_models_state()
        if not self._camera_ok and self.cam_combo.count() == 1 and self.cam_combo.itemData(0) is None:
            self.cam_combo.setItemText(0, tr(self.lang, "no_cam_item"))
        is_job_busy = (
            self._active_job_id is not None
            or (self._offline_job_thread is not None and self._offline_job_thread.is_alive())
        )
        if not self._live_active and not is_job_busy:
            self.status_lbl.setText(tr(self.lang, "status_ready"))
        self._save_settings()

    def _on_pane_clicked(self, pane: str) -> None:
        if pane != self._big_pane:
            self._big_pane = pane
            self._apply_pip_layout()

    def _toggle_media_fit_mode(self) -> None:
        self._media_fit_mode = "fill" if self._media_fit_mode == "fit" else "fit"
        self._update_fit_mode_button()
        self._apply_media_fit_mode()

    def _update_fit_mode_button(self) -> None:
        if not hasattr(self, "btn_fit_mode"):
            return
        if self.lang == "zh":
            self.btn_fit_mode.setText("适应 · 切铺满" if self._media_fit_mode == "fit" else "铺满 · 切适应")
        else:
            self.btn_fit_mode.setText("Fit · Fill" if self._media_fit_mode == "fit" else "Fill · Fit")

    def _apply_media_fit_mode(self) -> None:
        is_file_mode = hasattr(self, "ctrl_stack") and self.ctrl_stack.currentIndex() != 0
        if hasattr(self, "btn_fit_mode"):
            self.btn_fit_mode.setVisible(is_file_mode)
        if is_file_mode:
            self.local_lbl.set_fill_mode(self._media_fit_mode, ambient_blur=True)
            self.remote_lbl.set_fill_mode(self._media_fit_mode, ambient_blur=True)
            if self.local_video_player is not None:
                self.local_video_player.set_fill_mode(self._media_fit_mode)
            if self.remote_video_player is not None:
                self.remote_video_player.set_fill_mode(self._media_fit_mode)
        else:
            self.local_lbl.set_fill_mode("fill", ambient_blur=False)
            self.remote_lbl.set_fill_mode("fill", ambient_blur=False)

    def _stop_stage_video_players(self, *, local: bool = True, remote: bool = True) -> None:
        if local:
            if self.local_video_player is not None:
                self.local_video_player.stop_and_clear()
            if hasattr(self, "local_stage_stack"):
                self.local_stage_stack.setCurrentWidget(self.local_lbl)
        if remote:
            if self.remote_video_player is not None:
                self.remote_video_player.stop_and_clear()
            if hasattr(self, "remote_stage_stack"):
                self.remote_stage_stack.setCurrentWidget(self.remote_lbl)
        self._update_sync_video_button()

    def _update_sync_video_button(self) -> None:
        if self.remote_video_player is not None and self.remote_video_player.btn_sync is not None:
            both = (
                self.local_video_player is not None
                and self.local_video_player.has_video()
                and self.remote_video_player.has_video()
            )
            self.remote_video_player.btn_sync.setVisible(both)

    def _toggle_sync_video_playback(self) -> None:
        if self.local_video_player is None or self.remote_video_player is None:
            return
        if not (self.local_video_player.has_video() and self.remote_video_player.has_video()):
            return
        if self.remote_video_player.is_playing():
            self.local_video_player.pause()
            self.remote_video_player.pause()
        else:
            pos = self.remote_video_player.player.position()
            dur = self.remote_video_player.player.duration()
            if dur > 0 and pos >= dur - 50:
                pos = 0
            # Mute left original video during A/B sync so audio doesn't echo
            self.local_video_player.set_muted(True)
            self.local_video_player.seek(pos)
            self.remote_video_player.seek(pos)
            self.local_video_player.play()
            self.remote_video_player.play()

    def _show_local_media(self, path: str | None) -> None:
        if path and Path(path).is_file() and Path(path).suffix.lower() in _VIDEO_EXTS:
            self._latest_local_bgr = self._load_media_preview_bgr(path)
            if self.local_video_player is not None:
                self.local_video_player.set_fill_mode(self._media_fit_mode)
                self.local_video_player.load_video(path, auto_play=False)
                self.local_stage_stack.setCurrentWidget(self.local_video_player)
                self._update_sync_video_button()
                return
            if self._latest_local_bgr is not None:
                self.local_lbl.setPixmap(_bgr_to_pixmap(self._latest_local_bgr, self.local_lbl))
                self.local_stage_stack.setCurrentWidget(self.local_lbl)
                return
        self._stop_stage_video_players(local=True, remote=False)
        img = self._load_media_preview_bgr(path) if path else None
        if img is not None:
            self._latest_local_bgr = img
            self.local_lbl.setPixmap(_bgr_to_pixmap(img, self.local_lbl))
            QTimer.singleShot(0, self._refresh_stage_pixmaps)
        elif path:
            self._latest_local_bgr = None
            self.local_lbl.clear()
            self.local_lbl.setText(Path(path).name)
        else:
            self._latest_local_bgr = None
            self.local_lbl.clear()
            self.local_lbl.setText(tr(self.lang, "stage_file_hint"))

    def _show_remote_media(self, out_path: str, *, auto_play: bool = True) -> None:
        if Path(out_path).is_file() and Path(out_path).suffix.lower() in _VIDEO_EXTS:
            self.latest_remote_bgr = self._load_media_preview_bgr(out_path)
            if self.remote_video_player is not None:
                self.remote_video_player.set_fill_mode(self._media_fit_mode)
                self.remote_video_player.load_video(out_path, auto_play=auto_play)
                self.remote_stage_stack.setCurrentWidget(self.remote_video_player)
                self._update_sync_video_button()
                return
        self._stop_stage_video_players(local=False, remote=True)
        img = self._load_media_preview_bgr(out_path)
        if img is not None:
            self.latest_remote_bgr = img
            self.remote_lbl.setPixmap(_bgr_to_pixmap(img, self.remote_lbl))
        else:
            self.latest_remote_bgr = None
            self.remote_lbl.clear()
            self.remote_lbl.setText(tr(self.lang, "video_done", out=out_path))

    def _apply_pip_layout(self) -> None:
        while self.stage_grid.count():
            self.stage_grid.takeAt(0)
        is_file_mode = hasattr(self, "ctrl_stack") and self.ctrl_stack.currentIndex() != 0
        if is_file_mode:
            # 50/50 Side-by-Side Comparison Stage for Image/Video modes (Before Left | After Right)
            self.preview_box.setMinimumSize(240, 260)
            self.preview_box.setMaximumSize(16777215, 16777215)
            self.preview_box.setCursor(Qt.CursorShape.ArrowCursor)
            self.preview_box.setProperty("pip", False)
            self.preview_box.style().unpolish(self.preview_box)
            self.preview_box.style().polish(self.preview_box)
            self.program_box.setMinimumSize(240, 260)
            self.program_box.setMaximumSize(16777215, 16777215)
            self.program_box.setCursor(Qt.CursorShape.ArrowCursor)
            self.program_box.setProperty("pip", False)
            self.program_box.style().unpolish(self.program_box)
            self.program_box.style().polish(self.program_box)
            self.stage_grid.setHorizontalSpacing(10)
            self.stage_grid.addWidget(self.preview_box, 0, 0)
            self.stage_grid.addWidget(self.program_box, 0, 1)
            self.stage_grid.setColumnStretch(0, 1)
            self.stage_grid.setColumnStretch(1, 1)
        else:
            # Live mode: Full-stage Program + Top-Right Camera PiP
            self.stage_grid.setColumnStretch(0, 1)
            self.stage_grid.setColumnStretch(1, 0)
            big_w = self.program_box if self._big_pane == "program" else self.preview_box
            pip_w = self.preview_box if self._big_pane == "program" else self.program_box
            big_w.setMinimumSize(360, 280)
            big_w.setMaximumSize(16777215, 16777215)
            big_w.setCursor(Qt.CursorShape.ArrowCursor)
            big_w.setProperty("pip", False)
            big_w.style().unpolish(big_w)
            big_w.style().polish(big_w)
            pip_w.setFixedSize(184, 210)
            pip_w.setCursor(Qt.CursorShape.PointingHandCursor)
            pip_w.setProperty("pip", True)
            pip_w.style().unpolish(pip_w)
            pip_w.style().polish(pip_w)
            self.stage_grid.addWidget(big_w, 0, 0)
            self.stage_grid.addWidget(pip_w, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
            pip_w.raise_()
        self._apply_media_fit_mode()
        self._update_fit_mode_button()
        QTimer.singleShot(0, self._refresh_stage_pixmaps)

    def _refresh_stage_pixmaps(self) -> None:
        if getattr(self, "_latest_local_bgr", None) is not None and not self._live_active:
            self.local_lbl.setPixmap(_bgr_to_pixmap(self._latest_local_bgr, self.local_lbl))
        if self.latest_remote_bgr is not None and not self._live_active:
            self.remote_lbl.setPixmap(_bgr_to_pixmap(self.latest_remote_bgr, self.remote_lbl))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_stage_pixmaps()

    def _refresh_tuning_snapshot(self) -> tuple[ProcessorOptions, Literal["largest", "all"]]:
        opts = self._current_processor_options()
        policy: Literal["largest", "all"] = "all" if self.many_faces_chk.isChecked() else "largest"
        with self._tuning_lock:
            self._tuning_snapshot = (opts, policy)
        return opts, policy

    def _get_tuning_snapshot(self) -> tuple[ProcessorOptions, Literal["largest", "all"]]:
        with self._tuning_lock:
            return self._tuning_snapshot

    def _on_tuning_changed(self) -> None:
        opts, policy = self._refresh_tuning_snapshot()
        if not self._live_active:
            return
        if self._local_live_thread is not None and self._local_live_thread.is_alive():
            return
        self.webrtc.patch_config(
            enhance_strength=opts.enhance_strength,
            color_match=opts.color_match,
            color_match_mode=opts.color_match_mode,
            mouth_mask=opts.mouth_mask,
            swap_opacity=opts.swap_opacity,
            detect_interval=opts.detect_interval,
            mask_blur=opts.mask_blur,
            face_scale=opts.face_scale,
            target_face_policy=policy,
            use_occluder=opts.use_occluder,
        )

    def _current_processor_options(self) -> ProcessorOptions:
        return ProcessorOptions(
            enhance_strength=0.35,
            color_match=True,
            color_match_mode="lab",
            mouth_mask=self.mouth_mask_chk.isChecked(),
            swap_opacity=1.0,
            detect_interval=1,
            mask_blur=0.30,
            face_scale=1.00,
            use_occluder=True,
        )

    def _selected_quality_spec(self) -> tuple[str, int, int, int]:
        q = str(self.quality_combo.currentData() or "480p30")
        preset_map = {
            "360p15": (640, 360, 15),
            "480p15": (854, 480, 15),
            "480p30": (854, 480, 30),
            "720p24": (1280, 720, 24),
            "720p30": (1280, 720, 30),
            "720p60": (1280, 720, 60),
        }
        w, h, fps = preset_map.get(q, (854, 480, 30))
        return q, w, h, fps

    def _on_cam_combo_changed(self) -> None:
        if self.camera.is_open or self._live_active:
            idx = self.cam_combo.currentData()
            if idx is not None:
                _q, w, h, fps = self._selected_quality_spec()
                try:
                    self.camera.open(int(idx), width=w, height=h, fps=fps)
                except (RuntimeError, OSError, ValueError):
                    pass

    def _toggle_pause_live(self) -> None:
        if not self._live_active:
            return
        self._live_paused = not self._live_paused
        if self.lang == "zh":
            self.btn_pause_live.setText("恢复画面" if self._live_paused else "暂停画面")
        else:
            self.btn_pause_live.setText("Resume" if self._live_paused else "Pause")
        if self._local_live_thread is None or not self._local_live_thread.is_alive():
            self.webrtc.patch_config(paused=self._live_paused)

    def _on_quality_changed(self) -> None:
        q, w, h, fps = self._selected_quality_spec()
        if self.camera.is_open:
            idx = self.cam_combo.currentData()
            if idx is not None:
                try:
                    self.camera.open(int(idx), width=w, height=h, fps=fps)
                except (RuntimeError, OSError, ValueError):
                    pass
        if self._live_active and (self._local_live_thread is None or not self._local_live_thread.is_alive()):
            self.webrtc.patch_config(quality=q)

    def _toggle_vcam(self, checked: bool) -> None:
        if not checked:
            self.vcam.stop()
            self.btn_vcam.setText(tr(self.lang, "vcam_start"))
            self._update_program_badge()
            return
        _q, w, h, fps = self._selected_quality_spec()
        ok, msg = self.vcam.start(width=w, height=h, fps=fps, lang=self.lang)
        if not ok:
            self.btn_vcam.setChecked(False)
            QMessageBox.information(self, tr(self.lang, "dlg_notice"), msg)
        else:
            self.btn_vcam.setText(tr(self.lang, "vcam_stop"))
        self.status_lbl.setText(tr(self.lang, "status_prefix", msg=msg))
        self._update_program_badge()
        self._update_fit_mode_button()

    def _update_program_badge(self) -> None:
        parts = []
        if self.latest_remote_bgr is not None:
            parts.append(tr(self.lang, "badge_live"))
        if self._rec_container is not None:
            parts.append(tr(self.lang, "badge_rec"))
        if self.vcam.active:
            parts.append(tr(self.lang, "badge_vcam"))
        self.program_badge_lbl.setText(" · ".join(parts) if parts else tr(self.lang, "badge_idle"))

    def _load_default_presets(self) -> None:
        if self._preset_sources and not self.source_path:
            self._set_source_file(str(self._preset_sources[0]))
        if self._preset_targets:
            tgt_path = str(self._preset_targets[0])
            tgt_text = tr(self.lang, "src_selected", name=Path(tgt_path).name)
            if not self.server_target_path:
                self.server_target_path = tgt_path
                self._server_file_widgets[1].setText(tgt_text)
                self._set_target_thumb("server", tgt_path)
            if not self.local_target_path:
                self.local_target_path = tgt_path
                self._local_file_widgets[1].setText(tgt_text)
                self._set_target_thumb("local", tgt_path)
            if self.ctrl_stack.currentIndex() != 0:
                img = cv2.imread(tgt_path)
                if img is not None:
                    self.local_lbl.setPixmap(_bgr_to_pixmap(img, self.local_lbl))

    def _open_preset_gallery_dialog(self, focus: Literal["source", "target"] = "source") -> None:
        dlg = QDialog(self)
        dlg.setStyleSheet(DARK_QSS if self._is_dark_theme() else LIGHT_QSS)
        title_key = "source_title" if focus == "source" else "file_title_server"
        dlg.setWindowTitle(f"{tr(self.lang, 'load_demo')} · {tr(self.lang, title_key)}")
        dlg.resize(460, 460)
        outer = QVBoxLayout(dlg)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)

        def _pick_source(path: str) -> None:
            self._set_source_file(path)
            dlg.accept()

        def _pick_target(path: str) -> None:
            self._apply_preset_target(path)
            dlg.accept()

        items = self._preset_sources if focus == "source" else (self._preset_targets or self._preset_sources)
        cur_path = self.source_path if focus == "source" else (self.server_target_path or self.local_target_path)
        lay.addWidget(QLabel(f"<b>{tr(self.lang, title_key)}</b>"))
        grid = QGridLayout()
        for idx, p in enumerate(items):
            btn = QPushButton()
            btn.setFixedSize(96, 96)
            btn.setIcon(QIcon(QPixmap(str(p))))
            btn.setIconSize(QSize(86, 86))
            if cur_path and Path(cur_path) == p:
                btn.setStyleSheet("border: 2px solid #3b82f6; border-radius: 8px;")
            btn.clicked.connect(
                lambda _=False, path=str(p): (_pick_source(path) if focus == "source" else _pick_target(path))
            )
            grid.addWidget(btn, idx // 4, idx % 4)
        lay.addLayout(grid)
        lay.addStretch(1)

        scroll.setWidget(inner)
        outer.addWidget(scroll)
        dlg.exec()

    def _apply_preset_target(self, path: str) -> None:
        if Path(path).is_file():
            self.server_target_path = path
            self.local_target_path = path
            tgt_text = tr(self.lang, "src_selected", name=Path(path).name)
            self._server_file_widgets[1].setText(tgt_text)
            self._local_file_widgets[1].setText(tgt_text)
            self._set_target_thumb("server", path)
            self._set_target_thumb("local", path)
            self._reset_result_stage()
            self.btn_open_output.setVisible(False)
            self.remote_lbl.clear()
            self.remote_lbl.setText(tr(self.lang, "stage_remote_empty"))
            if self.ctrl_stack.currentIndex() != 0:
                self._show_local_media(path)

    def _switch_mode(self, idx: int) -> None:
        self._job_epoch += 1
        if self._active_job_id or (self._server_job_thread is not None and self._server_job_thread.is_alive()):
            self._cancel_server_file_job()
        if self._offline_job_thread is not None and self._offline_job_thread.is_alive():
            self._cancel_offline()
        self.ctrl_stack.setCurrentIndex(idx)
        for i in range(self.ctrl_stack.count()):
            page = self.ctrl_stack.widget(i)
            if page is not None:
                vpol = QSizePolicy.Policy.Preferred if i == idx else QSizePolicy.Policy.Ignored
                page.setSizePolicy(QSizePolicy.Policy.Preferred, vpol)
                page.adjustSize()
        self.ctrl_stack.adjustSize()
        self.progress_bar.setVisible(False)
        is_live = idx == 0
        self.lbl_source_title.setText(f"<b>{tr(self.lang, 'source_title_live' if is_live else 'source_title')}</b>")
        self.preview_hdr_lbl.setText(tr(self.lang, "preview_hdr_live" if is_live else "preview_hdr"))
        self.program_hdr_lbl.setText(tr(self.lang, "program_hdr_live" if is_live else "program_hdr"))
        self._file_actions_box.setVisible(not is_live)
        if not is_live:
            is_local_tab = idx == 2
            self.btn_run_file.setText(tr(self.lang, "run_local" if is_local_tab else "run_server"))
            self.btn_cancel_file.setText(tr(self.lang, "cancel_local" if is_local_tab else "cancel_server"))
        # Reorder right dock so Step 1 always sits on top:
        # Live: [1. Face to Swap] -> [2. Camera & Live Controls]
        # File: [1. Original Media (Left Canvas)] -> [2. Face to Swap] -> [Submit/Cancel]
        self._dock_lay.removeWidget(self._source_card)
        self._dock_lay.removeWidget(self.ctrl_stack)
        self._dock_lay.removeWidget(self._file_actions_box)
        if is_live:
            self._dock_lay.insertWidget(0, self._source_card)
            self._dock_lay.insertWidget(1, self.ctrl_stack)
            self._dock_lay.insertWidget(2, self._file_actions_box)
        else:
            self._dock_lay.insertWidget(0, self.ctrl_stack)
            self._dock_lay.insertWidget(1, self._source_card)
            self._dock_lay.insertWidget(2, self._file_actions_box)
        self._apply_pip_layout()
        if idx != 0:
            if self._live_active:
                self._stop_live()
            tgt = self.local_target_path if idx == 2 else self.server_target_path
            self._show_local_media(tgt)
            self._reset_result_stage()
        else:
            self._stop_stage_video_players(local=True, remote=True)

    def _rescan_cameras(self) -> None:
        self.cam_combo.clear()
        cams = enumerate_cameras()
        self._camera_ok = bool(cams)
        self.btn_mode_live.setVisible(self._camera_ok)
        if cams:
            for dev in cams:
                self.cam_combo.addItem(dev.name, dev.index)
            self.status_lbl.setText(tr(self.lang, "status_cams_found", n=len(cams)))
        else:
            self.cam_combo.addItem(tr(self.lang, "no_cam_item"), None)
            self.status_lbl.setText(tr(self.lang, "status_no_cam_switched"))
            if self.ctrl_stack.currentIndex() == 0:
                self.btn_mode_file.setChecked(True)
                self._switch_mode(1)

    def _is_dark_theme(self) -> bool:
        app_inst = QApplication.instance()
        if app_inst is not None:
            hints = app_inst.styleHints()
            if hasattr(hints, "colorScheme"):
                scheme = hints.colorScheme()
                if scheme == Qt.ColorScheme.Light:
                    return False
                if scheme == Qt.ColorScheme.Dark:
                    return True
        return True

    def _apply_system_theme(self, *_args: object) -> None:
        is_dark = self._is_dark_theme()
        qss = DARK_QSS if is_dark else LIGHT_QSS
        self.setStyleSheet(qss)
        if hasattr(self, "local_lbl"):
            self.local_lbl.set_dark_theme(is_dark)
        if hasattr(self, "remote_lbl"):
            self.remote_lbl.set_dark_theme(is_dark)

    def _open_settings_dialog(self) -> None:
        if self._right_stack.currentIndex() == 1:
            self._close_settings_and_save()
            return
        self._apply_system_theme()
        self._right_stack.setCurrentIndex(1)
        self.btn_conn_toggle.setChecked(True)

    def _close_settings_and_save(self) -> None:
        self._save_settings()
        self._right_stack.setCurrentIndex(0)
        self.btn_conn_toggle.setChecked(False)

    def _effective_models_dir(self) -> str | None:
        raw = self.models_dir_input.text().strip() if hasattr(self, "models_dir_input") else ""
        return raw or None

    def _refresh_local_models_state(self) -> None:
        reg = ModelRegistry(models_dir=self._effective_models_dir())
        ready = all(reg.resolve_path(s).is_file() for s in reg.specs)
        self._local_models_ok = ready
        self.btn_mode_local.setVisible(ready)
        self.local_direct_chk.setEnabled(ready)
        if not ready:
            self.local_direct_chk.setChecked(False)
            if self.ctrl_stack.currentIndex() == 2:
                self.btn_mode_file.setChecked(True)
                self._switch_mode(1)
            self._models_status_lbl.setStyleSheet("")
            self._models_status_lbl.setText(
                "未检测到本机模型 — 已自动隐藏本机离线功能，默认使用服务端模式"
                if self.lang == "zh"
                else "No local models found — Local offline/direct modes hidden; using Server mode"
            )
        else:
            self._models_status_lbl.setStyleSheet(
                "color: #4ade80; font-size: 12px;" if self._is_dark_theme() else "color: #15803d; font-size: 12px;"
            )
            self._models_status_lbl.setText(
                f"✓ 本机模型已就绪: {reg.models_dir}"
                if self.lang == "zh"
                else f"✓ Local models ready: {reg.models_dir}"
            )

    def _on_models_dir_changed(self) -> None:
        self._save_settings()
        self._refresh_local_models_state()

    def _browse_models_dir(self) -> None:
        title = "选择 ONNX 模型目录" if self.lang == "zh" else "Select ONNX Models Directory"
        picked = QFileDialog.getExistingDirectory(self, title, self.models_dir_input.text().strip())
        if picked:
            self.models_dir_input.setText(picked)
            self._on_models_dir_changed()

    def _load_settings(self) -> None:
        s = QSettings("VisageWeave", "Desktop")
        self.server_input.setText(str(s.value("server_url", "http://127.0.0.1:8010")))
        self.token_input.setText(str(s.value("api_token", "dev-local-token-change-me")))
        self.models_dir_input.setText(str(s.value("models_dir", "")))
        q_idx = self.quality_combo.findData(str(s.value("quality", "480p30")))
        if q_idx >= 0:
            self.quality_combo.setCurrentIndex(q_idx)
        self.local_direct_chk.setChecked(str(s.value("local_direct", "true")).lower() == "true")
        # Always lock internal algorithm parameters to verified optimal defaults (never restore stale extreme sliders)
        self.enhance_slider.setValue(35)
        self.opacity_slider.setValue(100)
        self.color_match_chk.setChecked(True)
        self.mouth_mask_chk.setChecked(str(s.value("mouth_mask", "false")).lower() == "true")
        self.many_faces_chk.setChecked(str(s.value("many_faces", "false")).lower() == "true")
        self.use_occluder_chk.setChecked(True)
        self.mask_blur_slider.setValue(30)
        self.face_scale_slider.setValue(100)
        self.detect_interval_combo.setCurrentIndex(0)
        self.color_mode_combo.setCurrentIndex(0)
        self.rights_chk.setChecked(str(s.value("rights_ack", "false")).lower() == "true")
        self.consent_chk.setChecked(str(s.value("consent_ack", "false")).lower() == "true")
        # Re-evaluate local model availability AFTER loading models_dir and local_direct_chk
        self._refresh_local_models_state()

    def _save_settings(self) -> None:
        s = QSettings("VisageWeave", "Desktop")
        s.setValue("lang", self.lang)
        s.setValue("server_url", self.server_input.text().strip())
        s.setValue("api_token", self.token_input.text().strip())
        s.setValue("models_dir", self.models_dir_input.text().strip())
        s.setValue("quality", str(self.quality_combo.currentData() or "480p30"))
        s.setValue("local_direct", self.local_direct_chk.isChecked())
        s.setValue("enhance", 35)
        s.setValue("opacity", 100)
        s.setValue("color_match", True)
        s.setValue("mouth_mask", self.mouth_mask_chk.isChecked())
        s.setValue("many_faces", self.many_faces_chk.isChecked())
        s.setValue("use_occluder", True)
        s.setValue("mask_blur", 30)
        s.setValue("face_scale", 100)
        s.setValue("detect_interval", 1)
        s.setValue("color_mode", "lab")
        s.setValue("rights_ack", self.rights_chk.isChecked())
        s.setValue("consent_ack", self.consent_chk.isChecked())

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not urls:
            return
        media_paths = [
            p
            for p in urls
            if Path(p).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".mkv", ".webm")
        ]
        if not media_paths:
            return
        # Drop on right-side source area -> set source portrait(s); otherwise set target file
        drop_x = event.position().x()
        if drop_x > self.width() * 0.72 and all(
            Path(p).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") for p in media_paths
        ):
            self._set_source_files(media_paths[:6])
        else:
            dropped = media_paths[0]
            if Path(dropped).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                self._apply_preset_target(dropped)
            else:
                self._reset_result_stage()
                self.server_target_path = dropped
                self.local_target_path = dropped
                self._server_file_widgets[1].setText(tr(self.lang, "src_selected", name=Path(dropped).name))
                self._local_file_widgets[1].setText(tr(self.lang, "src_selected", name=Path(dropped).name))
                self._set_target_thumb("server", dropped)
                self._set_target_thumb("local", dropped)
                self._show_local_media(dropped)

    def _probe_server(self) -> None:
        self._save_settings()
        base = self.server_input.text().strip().rstrip("/")
        token = self.token_input.text().strip()
        try:
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            r = httpx.get(f"{base}/v1/capabilities", headers=headers, timeout=5.0)
            r.raise_for_status()
            d = r.json()
            if d.get("auth_valid") is False:
                err_txt = "Invalid API Token" if self.lang == "en" else "访问令牌 (API Token) 无效"
                raise ValueError(err_txt)
            if d.get("models_ready"):
                ready = "OK" if self.lang == "en" else "模型就绪"
            else:
                missing_str = ", ".join(d.get("missing_models", []))
                ready = f"Missing: {missing_str}" if self.lang == "en" else f"缺少模型: {missing_str}"
            msg = tr(self.lang, "status_srv_ok", backend=d.get("active_backend"), ready=ready)
            self.status_lbl.setText(msg)
            self._status_dot.setStyleSheet("color: #22c55e; font-size: 10px;")
            self._settings_probe_lbl.setStyleSheet(
                "color: #4ade80; font-size: 12px;" if self._is_dark_theme() else "color: #15803d; font-size: 12px;"
            )
            self._settings_probe_lbl.setText(msg)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            msg = tr(self.lang, "status_srv_err", exc=exc)
            self.status_lbl.setText(msg)
            self._status_dot.setStyleSheet("color: #ef4444; font-size: 10px;")
            self._settings_probe_lbl.setStyleSheet(
                "color: #f87171; font-size: 12px;" if self._is_dark_theme() else "color: #dc2626; font-size: 12px;"
            )
            self._settings_probe_lbl.setText(msg)

    def _open_camera(self) -> None:
        idx = self.cam_combo.currentData()
        if idx is None:
            QMessageBox.information(self, tr(self.lang, "dlg_cam_title"), tr(self.lang, "dlg_cam_none"))
            return
        _q, cap_w, cap_h, fps = self._selected_quality_spec()
        try:
            self.camera.open(int(idx), width=cap_w, height=cap_h, fps=fps)
            self.status_lbl.setText(tr(self.lang, "status_cam_opened", idx=idx))
        except (RuntimeError, OSError, ValueError) as exc:
            QMessageBox.warning(self, tr(self.lang, "dlg_cam_title"), tr(self.lang, "dlg_cam_err", exc=exc))

    def _reset_result_stage(self) -> None:
        """Drop any stale swapped result so the After canvas never shows output of a previous pair."""
        if self._live_active:
            return
        self._stop_stage_video_players(local=False, remote=True)
        self.latest_remote_bgr = None
        self.last_output_path = None
        self.remote_lbl.clear()
        self.remote_lbl.setText(tr(self.lang, "stage_remote_empty"))
        if hasattr(self, "btn_open_output"):
            self.btn_open_output.setVisible(False)
        if hasattr(self, "progress_bar"):
            self.progress_bar.setVisible(False)
            self.progress_bar.setValue(0)
        self._update_program_badge()

    def _select_source(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr(self.lang, "pick_source"), "", "Images (*.jpg *.jpeg *.png *.webp)"
        )
        if paths:
            self._set_source_files(paths[:6])

    def _set_source_file(self, path: str) -> None:
        self._set_source_files([path])

    def _set_source_files(self, paths: list[str]) -> None:
        if not paths:
            return
        if list(paths) != self.source_paths:
            self._reset_result_stage()
        self.source_paths = list(paths)
        path = paths[0]
        self.source_path = path
        suffix = f" (+{len(paths) - 1})" if len(paths) > 1 else ""
        self.src_lbl.setText(tr(self.lang, "src_selected", name=Path(path).name) + suffix)
        self.src_thumb.setToolTip("\n".join(Path(p).name for p in paths))
        img = cv2.imread(path)
        if img is not None:
            self.src_thumb.setPixmap(_bgr_to_pixmap(img, self.src_thumb))
        if self._live_active:
            if self._local_live_thread is not None and self._local_live_thread.is_alive():
                self._local_live_source_dirty.set()
            else:
                self.webrtc.hot_swap_source(self.source_paths, self.token_input.text().strip())

    def _select_target(self, lbl: QLabel, slot: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr(self.lang, "pick_target"), "", "Media (*.jpg *.jpeg *.png *.webp *.mp4 *.mov *.mkv *.webm)"
        )
        if path:
            self._reset_result_stage()
            if slot == "local":
                self.local_target_path = path
            else:
                self.server_target_path = path
            lbl.setText(tr(self.lang, "src_selected", name=Path(path).name))
            self._set_target_thumb(slot, path)
            self._show_local_media(path)

    def _start_live(self) -> None:
        if self._live_active:
            self._stop_live()
        self._live_paused = False
        self.btn_pause_live.setText("暂停画面" if self.lang == "zh" else "Pause")
        use_local_direct = bool(getattr(self, "_local_models_ok", False)) and self.local_direct_chk.isChecked()
        if not self.rights_chk.isChecked() or (not use_local_direct and not self.consent_chk.isChecked()):
            msg_key = "dlg_rights_msg" if use_local_direct else "dlg_consent_msg"
            QMessageBox.warning(self, tr(self.lang, "dlg_consent_title"), tr(self.lang, msg_key))
            return
        if not self.source_path:
            QMessageBox.warning(self, tr(self.lang, "dlg_missing_src_title"), tr(self.lang, "dlg_missing_src_msg"))
            return
        if use_local_direct:
            self._start_local_direct_live()
            return
        q, cap_w, cap_h, fps = self._selected_quality_spec()
        if not self.camera.is_open:
            idx = self.cam_combo.currentData()
            if idx is None:
                QMessageBox.information(self, tr(self.lang, "dlg_cam_title"), tr(self.lang, "dlg_cam_none"))
                return
            try:
                self.camera.open(int(idx), width=cap_w, height=cap_h, fps=fps)
            except (RuntimeError, OSError, ValueError) as exc:
                QMessageBox.warning(self, tr(self.lang, "dlg_cam_title"), tr(self.lang, "dlg_cam_err", exc=exc))
                return
        opts = self._current_processor_options()
        self._live_epoch += 1
        self._live_active = True
        self.webrtc.start(
            server_url=self.server_input.text().strip(),
            api_token=self.token_input.text().strip(),
            source_image_path=self.source_paths or [self.source_path],
            quality=q,
            fps=fps,
            enhance_strength=opts.enhance_strength,
            color_match=opts.color_match,
            mouth_mask=opts.mouth_mask,
            swap_opacity=opts.swap_opacity,
            detect_interval=opts.detect_interval,
            color_match_mode=opts.color_match_mode,
            mask_blur=opts.mask_blur,
            face_scale=opts.face_scale,
            target_face_policy="all" if self.many_faces_chk.isChecked() else "largest",
            use_occluder=opts.use_occluder,
        )
        self.status_lbl.setText(tr(self.lang, "status_live_connecting"))

    def _start_local_direct_live(self) -> None:
        _q, cap_w, cap_h, fps = self._selected_quality_spec()
        if not self.camera.is_open:
            idx = self.cam_combo.currentData()
            if idx is None:
                QMessageBox.information(self, tr(self.lang, "dlg_cam_title"), tr(self.lang, "dlg_cam_none"))
                return
            try:
                self.camera.open(int(idx), width=cap_w, height=cap_h, fps=fps)
            except (RuntimeError, OSError, ValueError) as exc:
                QMessageBox.warning(self, tr(self.lang, "dlg_cam_title"), tr(self.lang, "dlg_cam_err", exc=exc))
                return

        self._refresh_tuning_snapshot()
        self._local_live_stop.clear()
        self._local_live_source_dirty.clear()
        self._live_epoch += 1
        live_epoch = self._live_epoch
        self._live_active = True
        models_dir_snapshot = self._effective_models_dir()
        self.status_lbl.setText(
            "状态：正在启动本机直连 GPU 实时推理…" if self.lang == "zh" else "Status: Starting Local Direct GPU Live…"
        )

        def _worker() -> None:
            reg = ModelRegistry(models_dir=models_dir_snapshot)
            pipe: FacePipeline | None = None
            try:
                pipe = FacePipeline.from_registry(reg, prefer_fast_enhancer=True, live_mode=True)

                def _load_src_emb(paths: list[str]) -> np.ndarray | None:
                    embs: list[np.ndarray] = []
                    for p in paths:
                        img = cv2.imread(p)
                        if img is None:
                            continue
                        faces = pipe.analyzer.detect(img)
                        if not faces:
                            continue
                        best = max(
                            faces,
                            key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
                        )
                        embs.append(pipe.analyzer.extract_embedding(img, best.kps))
                    return average_embeddings(embs) if embs else None

                src_emb = _load_src_emb(self.source_paths or ([self.source_path] if self.source_path else []))
                if src_emb is None:
                    self.error_signal.emit("No face detected in source portrait.")
                    return

                self.status_signal.emit(f"Local Direct GPU ({reg.active_backend})")
                last_seq = -1
                fps_t0 = time.perf_counter()
                fps_count = 0
                swapped_count = 0
                while not self._local_live_stop.is_set() and live_epoch == self._live_epoch:
                    if self._local_live_source_dirty.is_set():
                        self._local_live_source_dirty.clear()
                        new_emb = _load_src_emb(self.source_paths or ([self.source_path] if self.source_path else []))
                        if new_emb is not None:
                            src_emb = new_emb
                            pipe.clear_live_cache()

                    if self._live_paused:
                        time.sleep(0.02)
                        continue
                    bgr, seq = self.camera.read_latest()
                    if bgr is None or seq == last_seq:
                        time.sleep(0.004)
                        continue
                    last_seq = seq
                    opts, policy = self._get_tuning_snapshot()
                    res = pipe.process_frame(bgr, src_emb, target_policy=policy, options=opts)
                    if live_epoch == self._live_epoch:
                        self.remote_frame_signal.emit(res.image_bgr)
                    fps_count += 1
                    if res.swapped:
                        swapped_count += 1
                    now = time.perf_counter()
                    if now - fps_t0 >= 1.0:
                        fps_val = fps_count / (now - fps_t0)
                        swap_rate = (swapped_count * 100.0 / fps_count) if fps_count > 0 else 0.0
                        print(
                            f"[VW-METRICS] platform=desktop mode=local model={pipe.swap_model_name} "
                            f"accel={reg.active_backend} fps={fps_val:.1f} swap_rate={swap_rate:.1f}% "
                            f"total_ms={res.stats.total_ms:.1f} det_ms={res.stats.detect_ms:.1f} "
                            f"swap_ms={res.stats.swap_ms:.1f} enh_ms={res.stats.enhance_ms:.1f} "
                            f"bypass_reason={res.bypass_reason or 'none'}",
                            flush=True,
                        )
                        swapped_count = 0
                        self.status_signal.emit(
                            f"Local Direct GPU · {fps_val:.1f} FPS · {res.stats.total_ms:.1f}ms ({reg.active_backend})"
                        )
                        fps_t0 = now
                        fps_count = 0
            except Exception as worker_exc:  # noqa: BLE001 - top-level background worker fault boundary
                if not self._local_live_stop.is_set() and live_epoch == self._live_epoch:
                    self.error_signal.emit(f"Local Direct GPU Live failed: {worker_exc}")
            finally:
                if live_epoch == self._live_epoch:
                    self._live_active = False
                    self.live_stopped_signal.emit()
                pipe = None
                reg.unload_all()

        thread = threading.Thread(target=_worker, daemon=True, name="vw-local-live")
        self._local_live_thread = thread
        thread.start()

    @Slot()
    def _on_live_stopped(self) -> None:
        if self._live_active:
            self._live_active = False
        self._stop_recording()
        if self.vcam.active:
            self.vcam.stop()
            self.btn_vcam.setChecked(False)
            self.btn_vcam.setText(tr(self.lang, "vcam_start"))
        self.latest_remote_bgr = None
        self._update_program_badge()
        self._update_fit_mode_button()

    def _stop_live(self) -> None:
        self._live_epoch += 1
        self._live_active = False
        self._local_live_stop.set()
        if self._local_live_thread is not None and self._local_live_thread.is_alive():
            self._local_live_thread.join(timeout=2.0)
        self._local_live_thread = None
        self._stop_recording()
        if self.vcam.active:
            self.vcam.stop()
            self.btn_vcam.setChecked(False)
            self.btn_vcam.setText(tr(self.lang, "vcam_start"))
        self.latest_remote_bgr = None
        self._update_program_badge()
        self._update_fit_mode_button()
        self.webrtc.stop()
        self.camera.close()
        self.local_lbl.clear()
        self.local_lbl.setText(tr(self.lang, "stage_local_empty"))
        self.remote_lbl.clear()
        self.remote_lbl.setText(tr(self.lang, "status_live_stopped"))

    def _toggle_recording(self) -> None:
        if self._rec_container is not None:
            self._stop_recording()
            return
        if not self._live_active:
            QMessageBox.information(
                self,
                tr(self.lang, "dlg_notice"),
                "请先开启实时换脸后再开始录制。" if self.lang == "zh" else "Start Live Swap before recording.",
            )
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            tr(self.lang, "save_rec_title"),
            self._default_save_path("visageweave_recording.mp4"),
            "MP4 (*.mp4)",
        )
        if not out_path:
            return
        _q, q_w, q_h, fps = self._selected_quality_spec()
        if self.latest_remote_bgr is not None:
            h, w = self.latest_remote_bgr.shape[:2]
            w = max(2, w - (w % 2))
            h = max(2, h - (h % 2))
        else:
            w, h = q_w, q_h
        try:
            container = av.open(out_path, mode="w")
            stream = container.add_stream("h264", rate=fps)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, 1000)
            self._rec_container = container
            self._rec_stream = stream
            self._rec_start_mono = time.monotonic()
            self._rec_last_pts = -1
            rec_q: _py_queue.Queue[tuple[np.ndarray, int] | None] = _py_queue.Queue(maxsize=4)
            self._rec_queue = rec_q

            def _rec_worker() -> None:
                while True:
                    item = rec_q.get()
                    if item is None:
                        break
                    bgr_item, pts_ms = item
                    try:
                        resized = cv2.resize(bgr_item, (stream.width, stream.height))
                        frame = av.VideoFrame.from_ndarray(resized, format="bgr24")
                        frame.pts = pts_ms
                        frame.time_base = Fraction(1, 1000)
                        for pkt in stream.encode(frame):
                            container.mux(pkt)
                    except Exception as exc:  # noqa: BLE001
                        self.error_signal.emit(f"Recording interrupted: {exc}")
                        break

            self._rec_thread = threading.Thread(target=_rec_worker, daemon=True)
            self._rec_thread.start()
            self.btn_rec.setText(tr(self.lang, "stop_rec"))
            self._update_program_badge()
        except Exception as exc:  # noqa: BLE001 - surface recording codec/IO errors cleanly
            self.error_signal.emit(f"Recording failed: {exc}")

    def _stop_recording(self) -> None:
        if self._rec_queue is not None:
            try:
                self._rec_queue.put_nowait(None)
            except _py_queue.Full:
                with contextlib.suppress(_py_queue.Empty):
                    self._rec_queue.get_nowait()
                with contextlib.suppress(_py_queue.Full):
                    self._rec_queue.put_nowait(None)
        if self._rec_thread is not None and self._rec_thread.is_alive():
            self._rec_thread.join(timeout=3.0)
        self._rec_thread = None
        self._rec_queue = None
        if self._rec_container is not None and self._rec_stream is not None:
            try:
                for pkt in self._rec_stream.encode():
                    self._rec_container.mux(pkt)
            except Exception as exc:  # noqa: BLE001 - best-effort flush on stop
                self.error_signal.emit(f"Recording flush failed: {exc}")
            finally:
                self._rec_container.close()
        self._rec_container = None
        self._rec_stream = None
        self.btn_rec.setText(tr(self.lang, "start_rec"))
        self._update_program_badge()
        self._update_fit_mode_button()

    def _run_server_file_job(self) -> None:
        if self._server_job_thread is not None and self._server_job_thread.is_alive():
            return
        if not self.rights_chk.isChecked() or not self.consent_chk.isChecked():
            QMessageBox.warning(self, tr(self.lang, "dlg_consent_title"), tr(self.lang, "dlg_consent_msg"))
            return
        if not self.source_path or not self.server_target_path:
            QMessageBox.warning(self, tr(self.lang, "dlg_missing_media_title"), tr(self.lang, "dlg_missing_media_msg"))
            return
        ext = ".png" if Path(self.server_target_path).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".mp4"
        out_path, _ = QFileDialog.getSaveFileName(
            self, tr(self.lang, "save_out_title"), self._default_save_path(f"visageweave_out{ext}")
        )
        if not out_path:
            return

        base = self.server_input.text().strip().rstrip("/")
        token = self.token_input.text().strip()
        srcs = list(self.source_paths) if self.source_paths else [self.source_path]
        tgt = self.server_target_path
        opts, policy = self._refresh_tuning_snapshot()
        self._job_cancel_requested = False
        self._job_epoch += 1
        epoch = self._job_epoch
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._server_file_widgets[4].setEnabled(True)
        self.status_lbl.setText(tr(self.lang, "status_uploading"))

        def _worker() -> None:
            try:
                headers = {"Authorization": f"Bearer {token}"}
                tgt_mime = mimetypes.guess_type(tgt)[0] or "application/octet-stream"
                with httpx.Client(timeout=60.0) as client:
                    if len(srcs) > 1:
                        files_payload = [
                            ("files", DesktopWebRTCClient._encode_portrait_for_upload(Path(p)))
                            for p in srcs[:6]
                        ]
                        r1 = client.post(
                            f"{base}/v1/source-assets/blend",
                            headers=headers,
                            files=files_payload,
                        )
                    else:
                        r1 = client.post(
                            f"{base}/v1/source-assets",
                            headers=headers,
                            files={"file": DesktopWebRTCClient._encode_portrait_for_upload(Path(srcs[0]))},
                        )
                    r1.raise_for_status()
                    sid = r1.json()["asset_id"]
                    with open(tgt, "rb") as ft:
                        r2 = client.post(
                            f"{base}/v1/target-assets",
                            headers=headers,
                            files={"file": (Path(tgt).name, ft, tgt_mime)},
                        )
                    r2.raise_for_status()
                    tid = r2.json()["target_asset_id"]
                    if self._job_cancel_requested:
                        self.status_signal.emit(tr(self.lang, "local_cancelled"))
                        self.file_done_signal.emit("")
                        return
                    r3 = client.post(
                        f"{base}/v1/jobs",
                        headers=headers,
                        json={
                            "source_asset_id": sid,
                            "target_asset_id": tid,
                            "consent_acknowledged": True,
                            "enhance_strength": opts.enhance_strength,
                            "color_match": opts.color_match,
                            "color_match_mode": opts.color_match_mode,
                            "mouth_mask": opts.mouth_mask,
                            "swap_opacity": opts.swap_opacity,
                            "detect_interval": opts.detect_interval,
                            "mask_blur": opts.mask_blur,
                            "face_scale": opts.face_scale,
                            "target_face_policy": policy,
                            "use_occluder": opts.use_occluder,
                        },
                    )
                    r3.raise_for_status()
                    jid = r3.json()["job_id"]
                    self._active_job_id = jid
                    if self._job_cancel_requested:
                        with contextlib.suppress(httpx.HTTPError):
                            client.delete(f"{base}/v1/jobs/{jid}", headers=headers, timeout=5.0)
                        self.status_signal.emit(tr(self.lang, "local_cancelled"))
                        self.file_done_signal.emit("")
                        return
                    while not self._job_cancel_requested:
                        poll_resp = client.get(f"{base}/v1/jobs/{jid}", headers=headers)
                        poll_resp.raise_for_status()
                        st = poll_resp.json()
                        pct = int(st.get("progress", 0.0) * 100)
                        state_map_zh = {
                            "QUEUED": "排队中",
                            "PROCESSING": "处理中",
                            "COMPLETED": "已完成",
                            "FAILED": "失败",
                            "CANCELLED": "已取消",
                        }
                        disp_state = state_map_zh.get(st["state"], st["state"]) if self.lang == "zh" else st["state"]
                        self.file_progress_signal.emit(pct, tr(self.lang, "srv_job_progress", state=disp_state, pct=pct))
                        if st["state"] == "COMPLETED":
                            out_resp = client.get(f"{base}/v1/jobs/{jid}/output", headers=headers)
                            out_resp.raise_for_status()
                            if epoch == self._job_epoch and not self._job_cancel_requested:
                                Path(out_path).write_bytes(out_resp.content)
                                self.file_done_signal.emit(out_path)
                            break
                        if st["state"] == "CANCELLED":
                            if epoch == self._job_epoch:
                                self.status_signal.emit(tr(self.lang, "local_cancelled"))
                                self.file_done_signal.emit("")
                            break
                        if st["state"] == "FAILED":
                            raise RuntimeError(st.get("error_message") or disp_state)
                        time.sleep(0.5)
                    else:
                        if epoch == self._job_epoch:
                            self.status_signal.emit(tr(self.lang, "local_cancelled"))
                            self.file_done_signal.emit("")
            except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError) as exc:
                if epoch == self._job_epoch and not self._job_cancel_requested:
                    self.error_signal.emit(tr(self.lang, "srv_job_fail", exc=exc))
            finally:
                self._active_job_id = None

        t = threading.Thread(target=_worker, daemon=True)
        self._server_job_thread = t
        t.start()

    def _cancel_server_file_job(self) -> None:
        self._job_cancel_requested = True
        jid = self._active_job_id
        if jid:
            base = self.server_input.text().strip().rstrip("/")
            token = self.token_input.text().strip()

            def _do_delete() -> None:
                try:
                    httpx.delete(
                        f"{base}/v1/jobs/{jid}",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=10.0,
                    )
                except httpx.HTTPError:
                    pass

            threading.Thread(target=_do_delete, daemon=True).start()
        self.status_lbl.setText(tr(self.lang, "cancel_req"))

    def _cancel_offline(self) -> None:
        self._offline_cancel = True
        self.status_lbl.setText(tr(self.lang, "cancel_req"))

    def _run_offline(self) -> None:
        if self._offline_job_thread is not None and self._offline_job_thread.is_alive():
            return
        if not self.rights_chk.isChecked():
            QMessageBox.warning(self, tr(self.lang, "dlg_consent_title"), tr(self.lang, "dlg_rights_msg"))
            return
        if not self.source_path or not self.local_target_path:
            QMessageBox.warning(self, tr(self.lang, "dlg_missing_media_title"), tr(self.lang, "dlg_missing_media_msg"))
            return
        ext = ".png" if Path(self.local_target_path).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".mp4"
        out_path, _ = QFileDialog.getSaveFileName(
            self, tr(self.lang, "save_local_title"), self._default_save_path(f"visageweave_local{ext}")
        )
        if not out_path:
            return
        srcs = list(self.source_paths) if self.source_paths else [self.source_path]
        tgt = self.local_target_path
        opts = self._current_processor_options()
        policy = "all" if self.many_faces_chk.isChecked() else "largest"
        self._offline_cancel = False
        self._job_epoch += 1
        epoch = self._job_epoch
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._local_file_widgets[4].setEnabled(True)
        self.status_lbl.setText(tr(self.lang, "status_local_running"))

        models_dir_snapshot = self._effective_models_dir()

        def _worker() -> None:
            reg = ModelRegistry(models_dir=models_dir_snapshot)
            pipe: FacePipeline | None = None
            try:
                pipe = FacePipeline.from_registry(reg)
                if self._offline_cancel:
                    raise RuntimeError("Job cancelled")
                if Path(tgt).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    process_image_file(
                        pipe, srcs, tgt, out_path, target_face_policy=policy, options=opts  # type: ignore[arg-type]
                    )
                    self.file_progress_signal.emit(100, tr(self.lang, "local_img_done"))
                else:
                    def _cb(done: int, total: int) -> None:
                        pct = int((done / total) * 100) if total > 0 else 0
                        self.file_progress_signal.emit(pct, tr(self.lang, "local_vid_progress", done=done, total=total))
                    process_video_file(
                        pipe,
                        srcs,
                        tgt,
                        out_path,
                        target_face_policy=policy,  # type: ignore[arg-type]
                        progress_cb=_cb,
                        cancel_check=lambda: self._offline_cancel,
                        options=opts,
                    )
                if epoch == self._job_epoch and not self._offline_cancel:
                    self.file_done_signal.emit(out_path)
                else:
                    Path(out_path).unlink(missing_ok=True)
            except RuntimeError as exc:
                if str(exc) == "Job cancelled":
                    Path(out_path).unlink(missing_ok=True)
                    if epoch == self._job_epoch:
                        self.status_signal.emit(tr(self.lang, "local_cancelled"))
                        self.file_done_signal.emit("")
                elif epoch == self._job_epoch:
                    self.error_signal.emit(tr(self.lang, "local_fail", exc=exc))
            except Exception as exc:  # noqa: BLE001 - top-level offline worker fault boundary
                if epoch == self._job_epoch and not self._offline_cancel:
                    self.error_signal.emit(tr(self.lang, "local_fail", exc=exc))
            finally:
                pipe = None
                reg.unload_all()

        t = threading.Thread(target=_worker, daemon=True)
        self._offline_job_thread = t
        t.start()

    def _refresh_local_preview(self) -> None:
        if self.ctrl_stack.currentIndex() != 0:
            return
        bgr, _ = self.camera.read_latest()
        if bgr is not None:
            self.local_lbl.setPixmap(_bgr_to_pixmap(bgr, self.local_lbl))

    @Slot(object)
    def _on_remote_frame(self, bgr: np.ndarray) -> None:
        if not self._live_active:
            return
        self.latest_remote_bgr = bgr
        self.remote_lbl.setPixmap(_bgr_to_pixmap(bgr, self.remote_lbl))
        self._update_program_badge()
        self._update_fit_mode_button()
        if self.vcam.active:
            try:
                self.vcam.send(bgr)
            except Exception:  # noqa: BLE001 - isolate virtual camera write errors
                self.vcam.stop()
            if not self.vcam.active:
                self.btn_vcam.setChecked(False)
                self.btn_vcam.setText(tr(self.lang, "vcam_start"))
                self._update_program_badge()
        self._update_fit_mode_button()
        if self._rec_queue is not None:
            pts = max(self._rec_last_pts + 1, int((time.monotonic() - self._rec_start_mono) * 1000))
            self._rec_last_pts = pts
            with contextlib.suppress(_py_queue.Full):
                self._rec_queue.put_nowait((bgr.copy(), pts))

    @Slot(int, str)
    def _on_file_progress(self, pct: int, msg: str) -> None:
        if self.ctrl_stack.currentIndex() == 0:
            return
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(pct)
        self._server_file_widgets[4].setEnabled(True)
        self._local_file_widgets[4].setEnabled(True)
        self.status_lbl.setText(tr(self.lang, "status_prefix", msg=msg))

    def _open_last_output(self) -> None:
        if self.last_output_path and Path(self.last_output_path).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.last_output_path).resolve())))

    @Slot(str)
    def _on_file_done(self, out_path: str) -> None:
        self.progress_bar.setVisible(False)
        self._server_file_widgets[4].setEnabled(False)
        self._local_file_widgets[4].setEnabled(False)
        if not out_path:
            self.progress_bar.setValue(0)
            return
        self.last_output_path = out_path
        self.btn_open_output.setVisible(True)
        self.progress_bar.setValue(100)
        self.status_lbl.setText(tr(self.lang, "status_done", out=out_path))
        self._show_remote_media(out_path, auto_play=False)

    @Slot(str)
    def _on_status(self, text: str) -> None:
        self.status_lbl.setText(tr(self.lang, "status_prefix", msg=text))

    @Slot(str)
    def _on_error(self, msg: str) -> None:
        self.progress_bar.setVisible(False)
        self._server_file_widgets[4].setEnabled(False)
        self._local_file_widgets[4].setEnabled(False)
        self.status_lbl.setText(tr(self.lang, "error_prefix", msg=msg))
        QMessageBox.warning(self, tr(self.lang, "dlg_notice"), msg)

    def _cleanup_resources(self) -> None:
        if getattr(self, "_cleaned_up", False):
            return
        self._cleaned_up = True
        self._save_settings()
        self._job_epoch += 1
        self._cancel_offline()
        if self._active_job_id or (self._server_job_thread is not None and self._server_job_thread.is_alive()):
            self._cancel_server_file_job()
        self._stop_stage_video_players(local=True, remote=True)
        self._local_live_stop.set()
        if self._local_live_thread is not None and self._local_live_thread.is_alive():
            self._local_live_thread.join(timeout=2.0)
        self._stop_recording()
        self.vcam.stop()
        self.webrtc.shutdown()
        self.camera.close()

    def closeEvent(self, event) -> None:
        # Mature macOS Dock behavior: red close button hides window and keeps app icon in Dock;
        # Cmd+Q or Dock -> Quit sets _allow_quit=True and tears down cleanly.
        if sys.platform == "darwin" and not getattr(self, "_allow_quit", False):
            if self.local_video_player is not None:
                self.local_video_player.pause()
            if self.remote_video_player is not None:
                self.remote_video_player.pause()
            is_job_busy = bool(self._active_job_id) or (
                self._offline_job_thread is not None and self._offline_job_thread.is_alive()
            )
            if not self._live_active and not is_job_busy:
                self.camera.close()
            event.ignore()
            self.hide()
            return
        self._cleanup_resources()
        super().closeEvent(event)


def main() -> int:
    from .macos_ui import activate_dock_presence

    activate_dock_presence()
    app = QApplication(sys.argv)
    app.setApplicationName("VisageWeave")
    app.setApplicationDisplayName("VisageWeave")
    icon_path = _resource_path("assets/icon/app_icon.png")
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    win = MainWindow()

    if sys.platform == "darwin":
        from PySide6.QtCore import QEvent, QObject

        app.setQuitOnLastWindowClosed(False)

        class _MacDockEventFilter(QObject):
            def eventFilter(self, watched, event) -> bool:
                if event.type() == QEvent.Type.Quit:
                    win._allow_quit = True
                    return False
                if event.type() == QEvent.Type.ApplicationActivate:
                    if not win.isVisible() or win.isMinimized():
                        win.showNormal()
                    win.raise_()
                    win.activateWindow()
                return False

        dock_filter = _MacDockEventFilter(app)
        app.installEventFilter(dock_filter)

        def _on_about_to_quit() -> None:
            win._allow_quit = True
            win._cleanup_resources()

        app.aboutToQuit.connect(_on_about_to_quit)

    win.show()
    return app.exec()


if __name__ == "__main__":
    main()
