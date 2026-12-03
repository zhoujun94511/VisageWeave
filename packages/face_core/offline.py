"""Offline image and video processor (preserves original FPS and audio, no frame-drop)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np

from .arcface import average_embeddings
from .pipeline import FacePipeline
from .types import ProcessorOptions


def _extract_source_embedding(
    pipeline: FacePipeline,
    source_image_path: str | Path | Sequence[str | Path],
    source_face_index: int = 0,
) -> np.ndarray:
    paths: list[Path] = (
        [Path(source_image_path)]
        if isinstance(source_image_path, (str, Path))
        else [Path(p) for p in source_image_path][:6]
    )
    if not paths:
        raise ValueError("No source image provided")

    if len(paths) == 1:
        src_bgr = cv2.imread(str(paths[0]))
        if src_bgr is None:
            raise FileNotFoundError(f"Cannot read source image: {paths[0]}")
        src_faces = pipeline.analyzer.detect(src_bgr)
        if not src_faces:
            raise ValueError("No face detected in source image")
        idx = min(max(0, source_face_index), len(src_faces) - 1)
        return pipeline.analyzer.extract_embedding(src_bgr, src_faces[idx].kps)

    embs: list[np.ndarray] = []
    for p in paths:
        src_bgr = cv2.imread(str(p))
        if src_bgr is None:
            continue
        faces = pipeline.analyzer.detect(src_bgr)
        if not faces:
            continue
        best = max(
            faces,
            key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0]))
            * max(0.0, float(f.bbox[3] - f.bbox[1])),
        )
        embs.append(pipeline.analyzer.extract_embedding(src_bgr, best.kps))
    if not embs:
        raise ValueError("No face detected in provided source images")
    return average_embeddings(embs)


def process_image_file(
    pipeline: FacePipeline,
    source_image_path: str | Path | Sequence[str | Path],
    target_image_path: str | Path,
    output_path: str | Path,
    source_face_index: int = 0,
    target_face_policy: Literal["largest", "reject_multi", "all"] = "largest",
    options: ProcessorOptions | None = None,
) -> dict:
    tgt_bgr = cv2.imread(str(target_image_path))
    if tgt_bgr is None:
        raise FileNotFoundError(f"Cannot read target image: {target_image_path}")

    src_emb = _extract_source_embedding(pipeline, source_image_path, source_face_index)

    result = pipeline.process_frame(
        tgt_bgr, src_emb, target_policy=target_face_policy, options=options
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), result.image_bgr)
    return {
        "output_path": str(out),
        "swapped": result.swapped,
        "bypass_reason": result.bypass_reason,
        "total_ms": round(result.stats.total_ms, 2),
    }


def process_video_file(
    pipeline: FacePipeline,
    source_image_path: str | Path | Sequence[str | Path],
    target_video_path: str | Path,
    output_path: str | Path,
    source_face_index: int = 0,
    target_face_policy: Literal["largest", "reject_multi", "all"] = "largest",
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    options: ProcessorOptions | None = None,
) -> dict:
    """Process every video frame sequentially (no live frame-drop) and copy audio stream."""
    src_emb = _extract_source_embedding(pipeline, source_image_path, source_face_index)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    in_container = av.open(str(target_video_path))
    out_container = None
    processed = 0
    swapped_count = 0
    succeeded = False
    try:
        if not in_container.streams.video:
            raise ValueError("Target video contains no video stream")
        out_container = av.open(str(out_path), mode="w", options={"movflags": "faststart"})

        from fractions import Fraction

        in_video = in_container.streams.video[0]
        raw_fps = in_video.average_rate or in_video.guessed_rate or 25
        fps_val = max(1.0, min(120.0, float(raw_fps)))
        fps = Fraction(fps_val).limit_denominator(1001)
        total_frames = int(in_video.frames or 0)
        if total_frames <= 0 and in_container.duration is not None and fps_val > 0.0:
            total_frames = max(1, int((in_container.duration / av.time_base) * fps_val))

        raw_rot = in_video.metadata.get("rotate") or in_video.metadata.get("ROTATE")
        rotation = 0
        if raw_rot is not None:
            try:
                rotation = int(float(raw_rot)) % 360
            except (TypeError, ValueError):
                rotation = 0
        if rotation == 0:
            side_data = getattr(in_video, "side_data", None)
            if isinstance(side_data, dict):
                dm = side_data.get("DISPLAYMATRIX") or side_data.get("displaymatrix")
                if dm is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        rotation = (-round(float(dm))) % 360
            elif side_data:
                for sd in side_data:
                    if "DISPLAYMATRIX" in str(getattr(sd, "type", "")).upper():
                        rot_val = getattr(sd, "rotation", None)
                        if rot_val is not None:
                            with contextlib.suppress(TypeError, ValueError):
                                rotation = (-round(float(rot_val))) % 360
                            break

        raw_w, raw_h = int(in_video.width), int(in_video.height)
        if rotation in (90, 270):
            raw_w, raw_h = raw_h, raw_w
        out_w = max(2, raw_w & ~1)
        out_h = max(2, raw_h & ~1)
        out_video = out_container.add_stream("h264", rate=fps)
        out_video.width = out_w
        out_video.height = out_h
        out_video.pix_fmt = "yuv420p"
        out_video.options = {"crf": "20", "preset": "veryfast"}

        in_audio = in_container.streams.audio[0] if in_container.streams.audio else None
        out_audio = None
        if in_audio is not None:
            try:
                out_audio = out_container.add_stream_from_template(in_audio)
            except (av.FFmpegError, ValueError, RuntimeError):
                out_audio = None

        base_opts = options or ProcessorOptions()
        expr_restorer = getattr(
            getattr(pipeline, "processor_chain", None), "expression_restorer", None
        )
        allow_video_expr = bool(getattr(expr_restorer, "is_gpu_accelerated", False))
        video_opts = (
            base_opts
            if (not base_opts.expression_restore or allow_video_expr)
            else ProcessorOptions(
                enhance_strength=base_opts.enhance_strength,
                color_match=base_opts.color_match,
                color_match_mode=base_opts.color_match_mode,
                mouth_mask=base_opts.mouth_mask,
                swap_opacity=base_opts.swap_opacity,
                detect_interval=base_opts.detect_interval,
                mask_blur=base_opts.mask_blur,
                face_scale=base_opts.face_scale,
                use_occluder=base_opts.use_occluder,
                expression_restore=False,
            )
        )

        for packet in in_container.demux(
            *([in_video, in_audio] if out_audio is not None and in_audio is not None else [in_video])
        ):
            if packet.stream == in_video:
                for frame in packet.decode():
                    if cancel_check and cancel_check():
                        raise RuntimeError("Job cancelled")
                    bgr = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
                    if rotation == 90:
                        bgr = np.asarray(cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), dtype=np.uint8)
                    elif rotation == 180:
                        bgr = np.asarray(cv2.rotate(bgr, cv2.ROTATE_180), dtype=np.uint8)
                    elif rotation == 270:
                        bgr = np.asarray(cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), dtype=np.uint8)
                    res = pipeline.process_frame(
                        bgr, src_emb, target_policy=target_face_policy, options=video_opts
                    )
                    if res.swapped:
                        swapped_count += 1
                    out_bgr = res.image_bgr
                    if out_bgr.shape[1] != out_w or out_bgr.shape[0] != out_h:
                        out_bgr = np.asarray(cv2.resize(out_bgr, (out_w, out_h)), dtype=np.uint8)
                    new_frame = av.VideoFrame.from_ndarray(out_bgr, format="bgr24")
                    new_frame.pts = processed
                    for enc_pkt in out_video.encode(new_frame):
                        out_container.mux(enc_pkt)
                    processed += 1
                    if progress_cb:
                        progress_cb(processed, total_frames)
            elif (
                out_audio is not None
                and in_audio is not None
                and packet.stream == in_audio
                and packet.dts is not None
            ):
                try:
                    if packet.time_base is None and in_audio.time_base is not None:
                        packet.time_base = in_audio.time_base
                    if out_audio.time_base is not None:
                        packet.rescale_ts(out_audio.time_base)
                    packet.stream = out_audio
                    out_container.mux(packet)
                except (av.FFmpegError, ValueError, RuntimeError, TypeError):
                    out_audio = None

        for enc_pkt in out_video.encode():
            out_container.mux(enc_pkt)
        succeeded = True
    finally:
        if out_container is not None:
            out_container.close()
        in_container.close()
        if not succeeded:
            out_path.unlink(missing_ok=True)

    return {
        "output_path": str(out_path),
        "processed_frames": processed,
        "swapped_frames": swapped_count,
        "audio_preserved": out_audio is not None,
    }
