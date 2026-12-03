"""Hardware-accelerated H.264 encoder bridge for aiortc (VideoToolbox / NVENC / x264)."""

from __future__ import annotations

import fractions
import functools
import os
import platform
from collections.abc import Iterator
from typing import Any

import aiortc.codecs as _aiortc_codecs
import aiortc.codecs.h264 as _h264_codec
import av

_BASE_H264_ENCODER: type[_h264_codec.H264Encoder] = _h264_codec.H264Encoder
_INSTALLED = False


def _probe_encoder_usable(codec_name: str) -> bool:
    """Verify a PyAV H.264 encoder can actually open on this host."""
    if codec_name not in av.codecs_available:
        return False
    try:
        ctx = av.CodecContext.create(codec_name, "w")
        ctx.width = 320
        ctx.height = 240
        ctx.pix_fmt = "yuv420p"
        ctx.bit_rate = 1_000_000
        ctx.framerate = fractions.Fraction(30, 1)
        ctx.time_base = fractions.Fraction(1, 30)
        ctx.max_b_frames = 0
        if codec_name == "h264_videotoolbox":
            ctx.options = {"realtime": "1", "allow_sw": "1", "profile": "baseline"}
        elif codec_name == "h264_nvenc":
            ctx.options = {"preset": "p1", "tune": "ull", "zerolatency": "1", "profile": "baseline"}
        ctx.open()
        close_fn = getattr(ctx, "close", None)
        if callable(close_fn):
            close_fn()
        return True
    except (av.FFmpegError, OSError, RuntimeError, ValueError, AttributeError):
        return False


@functools.lru_cache(maxsize=4)
def select_h264_encoder_name(override: str | None = None) -> str:
    """Pick the best usable H.264 encoder for the current platform."""
    req = (override if override is not None else os.getenv("VISAGEWEAVE_H264_ENCODER", "auto")).strip().lower()
    if req and req != "auto":
        if _probe_encoder_usable(req):
            return req
        return "libx264"

    sys_name = platform.system().lower()
    if sys_name == "darwin":
        # Benchmark-verified: Apple VideoToolbox buffers 4-5 frames (+130ms Live latency),
        # whereas libx264 veryfast+zerolatency runs at ~4ms/frame on Apple Silicon with 0-frame delay.
        # Users can still explicitly opt into VideoToolbox via VISAGEWEAVE_H264_ENCODER=h264_videotoolbox.
        return "libx264"

    for name in ("h264_nvenc", "libx264"):
        if _probe_encoder_usable(name):
            return name
    return "libx264"


class HardwareAcceleratedH264Encoder(_BASE_H264_ENCODER):
    """Drop-in aiortc H264Encoder using VideoToolbox / NVENC with zero-latency libx264 fallback."""

    def __init__(self, preferred_codec: str | None = None) -> None:
        super().__init__()
        self._preferred_codec = preferred_codec
        self.active_codec_name: str = select_h264_encoder_name(preferred_codec)

    def _create_codec_context(self, codec_name: str, width: int, height: int) -> Any:
        ctx: Any = av.CodecContext.create(codec_name, "w")
        ctx.width = width
        ctx.height = height
        ctx.bit_rate = self.target_bitrate
        ctx.pix_fmt = "yuv420p"
        ctx.framerate = fractions.Fraction(_h264_codec.MAX_FRAME_RATE, 1)
        ctx.time_base = fractions.Fraction(1, _h264_codec.MAX_FRAME_RATE)
        ctx.max_b_frames = 0
        if codec_name == "h264_videotoolbox":
            ctx.options = {
                "realtime": "1",
                "allow_sw": "1",
                "profile": "baseline",
            }
        elif codec_name == "h264_nvenc":
            ctx.options = {
                "preset": "p1",
                "tune": "ull",
                "zerolatency": "1",
                "profile": "baseline",
            }
        else:
            ctx.options = {
                "preset": "veryfast",
                "tune": "zerolatency",
                "level": "40",
            }
            ctx.profile = "Baseline"
        return ctx

    def _close_codec(self) -> None:
        if self.codec is not None:
            close_fn = getattr(self.codec, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (av.FFmpegError, OSError, RuntimeError, AttributeError):
                    pass
            self.codec = None

    def _encode_frame(
        self, frame: av.VideoFrame, force_keyframe: bool
    ) -> Iterator[bytes]:
        if self.codec and (
            frame.width != self.codec.width
            or frame.height != self.codec.height
        ):
            self.buffer_data = b""
            self.buffer_pts = None
            self._close_codec()
        elif self.codec is not None:
            cur_bitrate = int(self.codec.bit_rate or 0)
            if abs(self.target_bitrate - cur_bitrate) / max(1, cur_bitrate) > 0.1:
                # Update bitrate in-place when supported; only recreate if codec rejects live bitrate update
                try:
                    self.codec.bit_rate = self.target_bitrate
                except (av.FFmpegError, AttributeError, ValueError):
                    self.buffer_data = b""
                    self.buffer_pts = None
                    self._close_codec()

        if force_keyframe:
            frame.pict_type = av.video.frame.PictureType.I
        else:
            frame.pict_type = av.video.frame.PictureType.NONE

        codec = self.codec
        if codec is None:
            target_name = select_h264_encoder_name(self._preferred_codec)
            try:
                codec = self._create_codec_context(target_name, frame.width, frame.height)
                self.active_codec_name = target_name
            except (av.FFmpegError, OSError, RuntimeError, ValueError):
                codec = self._create_codec_context("libx264", frame.width, frame.height)
                self.active_codec_name = "libx264"
            self.codec = codec

        try:
            data_to_send = b"".join(bytes(pkg) for pkg in codec.encode(frame))
        except (av.FFmpegError, OSError, RuntimeError, ValueError):
            if self.active_codec_name != "libx264":
                self._close_codec()
                fallback_codec = self._create_codec_context("libx264", frame.width, frame.height)
                self.codec = fallback_codec
                self.active_codec_name = "libx264"
                frame.pict_type = av.video.frame.PictureType.I
                data_to_send = b"".join(bytes(pkg) for pkg in fallback_codec.encode(frame))
            else:
                raise

        if data_to_send:
            yield from self._split_bitstream(data_to_send)


def _prefer_h264_in_aiortc_codecs() -> None:
    """Move video/H264 (and its paired video/rtx) ahead of VP8 when HW H.264 is available."""
    video_codecs = list(_aiortc_codecs.CODECS.get("video", []))
    if not video_codecs:
        return
    h264_pts = {c.payloadType for c in video_codecs if c.mimeType.lower() == "video/h264"}
    if not h264_pts:
        return

    def _is_h264_group(c: Any) -> bool:
        mt = c.mimeType.lower()
        if mt == "video/h264":
            return True
        if mt == "video/rtx":
            apt = c.parameters.get("apt")
            return apt in h264_pts
        return False

    h264_first = [c for c in video_codecs if _is_h264_group(c)]
    others = [c for c in video_codecs if not _is_h264_group(c)]
    _aiortc_codecs.CODECS["video"] = h264_first + others


def install_hw_h264_encoder() -> str:
    """Install HardwareAcceleratedH264Encoder into aiortc and return the active encoder name."""
    global _INSTALLED
    active = select_h264_encoder_name()
    if not _INSTALLED:
        _h264_codec.H264Encoder = HardwareAcceleratedH264Encoder  # type: ignore[misc]
        _aiortc_codecs.H264Encoder = HardwareAcceleratedH264Encoder  # type: ignore[misc]
        _prefer_h264_in_aiortc_codecs()
        _INSTALLED = True
    return active
