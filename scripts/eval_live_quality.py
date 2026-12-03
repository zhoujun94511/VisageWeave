"""Objective Live-mode quality harness (runs the REAL SessionVideoProcessorTrack queue path).

Feeds a 30 FPS synthetic head-motion stream (static / slow / fast) built from a real portrait, with
sensor noise, through the production live pipeline and measures what the user actually sees:

* ``lat_ms``     capture->emit latency per output frame (p50/p95)
* ``out_fps``    emitted frames per second
* ``nme``        swapped-face landmark error vs ground truth, % of inter-ocular distance (follow accuracy)
* ``id``         ArcFace cosine(output face, source identity) (swap strength; higher = better)
* ``ssim``       face-ROI SSIM vs a clean per-frame synchronous swap (ghosting / degradation)
* ``sharp``      face-ROI Laplacian-variance ratio vs the clean reference (blur; 1.0 = as sharp)
* ``flick``      static-segment frame-to-frame ROI change vs reference (shimmer / ghost flicker)
* ``leak``       high-pass NCC between output eye band and *target* eye band minus the reference's
                 (>0 means target features bleed through = ghost eyes)

Motion is whole-frame in-plane (translate/rotate/scale); yaw/pitch needs real footage.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import fractions
import json
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from aiortc import MediaStreamError, MediaStreamTrack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from packages.face_core import alignment
from packages.face_core import pipeline as pl
from packages.model_registry import ModelRegistry
from services.media.queue import SessionVideoProcessorTrack

W, H, FPS = 854, 480, 30
WARMUP_S, STATIC_S, SLOW_S, FAST_S = 0.7, 2.5, 4.0, 3.0
SEGMENTS = [("warmup", WARMUP_S), ("static", STATIC_S), ("slow", SLOW_S), ("fast", FAST_S)]


# --------------------------------------------------------------------------- scene
def _motion(seg: str, t: float) -> tuple[float, float, float, float]:
    """Return (dx, dy, rot_deg, scale) at local time ``t`` of a segment."""
    s2 = 2.0 * np.pi
    if seg == "slow":  # peak ~0.75 face-widths/s
        return 35 * np.sin(s2 * 0.5 * t), 10 * np.sin(s2 * 0.4 * t), 6 * np.sin(s2 * 0.5 * t), 1.0
    if seg == "fast":  # peak ~3 face-widths/s
        return 60 * np.sin(s2 * 1.2 * t), 14 * np.sin(s2 * 0.9 * t), 12 * np.sin(s2 * 1.2 * t), 1.0
    return 0.0, 0.0, 0.0, 1.0


class Scene:
    def __init__(self, analyzer: Any, target_path: Path, seed: int = 7) -> None:
        img = cv2.imread(str(target_path))
        faces = analyzer.detect(img)
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        s = 190.0 / float(f.bbox[3] - f.bbox[1])
        cx, cy = 0.5 * float(f.bbox[0] + f.bbox[2]), 0.5 * float(f.bbox[1] + f.bbox[3])
        m = np.array([[s, 0, W * 0.5 - s * cx], [0, s, H * 0.52 - s * cy]], dtype=np.float32)
        self.base = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        base_face = max(
            analyzer.detect(self.base), key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])
        )
        self.kps0 = base_face.kps.astype(np.float32)
        self.bbox0 = base_face.bbox.astype(np.float32)
        self.center = (float((self.bbox0[0] + self.bbox0[2]) / 2), float((self.bbox0[1] + self.bbox0[3]) / 2))
        rng = np.random.default_rng(seed)
        self.mats: list[np.ndarray] = []
        self.seg_of: list[str] = []
        self.frames: list[np.ndarray] = []
        for seg, dur in SEGMENTS:
            n = round(dur * FPS)
            for k in range(n):
                dx, dy, rot, sc = _motion(seg, k / FPS)
                mat = cv2.getRotationMatrix2D(self.center, rot, sc).astype(np.float32)
                mat[:, 2] += (dx, dy)
                fr = cv2.warpAffine(self.base, mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                noise = rng.normal(0.0, 2.0, fr.shape).astype(np.float32)
                self.frames.append(np.clip(fr.astype(np.float32) + noise, 0, 255).astype(np.uint8))
                self.mats.append(mat)
                self.seg_of.append(seg)

    def gt_kps(self, i: int) -> np.ndarray:
        return np.hstack([self.kps0, np.ones((5, 1), np.float32)]) @ self.mats[i].T

    def gt_roi(self, i: int, pad: float = 1.0) -> tuple[int, int, int, int]:
        b = self.bbox0
        pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], np.float32)
        q = pts @ self.mats[i].T
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * pad, (y1 - y0) * pad
        return (
            max(0, int(cx - w / 2)),
            max(0, int(cy - h / 2)),
            min(W, int(cx + w / 2)),
            min(H, int(cy + h / 2)),
        )


# --------------------------------------------------------------------------- real-time stream
class _SynthTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, frames: list[np.ndarray]) -> None:
        super().__init__()
        self._frames = frames
        self._i = 0
        self._t0 = 0.0
        self.t_cap: dict[int, float] = {}

    async def recv(self) -> av.VideoFrame:
        if self._i >= len(self._frames):
            raise MediaStreamError("end")
        if self._i == 0:
            self._t0 = time.monotonic()
        await asyncio.sleep(max(0.0, self._t0 + self._i / FPS - time.monotonic()))
        fr = av.VideoFrame.from_ndarray(self._frames[self._i], format="bgr24")
        fr.pts = self._i
        fr.time_base = fractions.Fraction(1, FPS)
        self.t_cap[self._i] = time.monotonic()
        self._i += 1
        return fr


async def run_stream(
    factory: Callable[[], Any], scene: Scene, emb: np.ndarray, opts: dict[str, Any]
) -> tuple[dict[int, tuple[float, np.ndarray]], dict[int, float]]:
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    src = _SynthTrack(scene.frames)
    track = SessionVideoProcessorTrack("eval", src, factory, executor, active_backend="eval")
    track.update_config(generation=2, source_embedding=emb, target_fps=FPS, max_width=W, **opts)
    outs: dict[int, tuple[float, np.ndarray]] = {}
    while True:
        try:
            fr = await asyncio.wait_for(track.recv(), timeout=1.5)
        except (TimeoutError, asyncio.CancelledError, MediaStreamError):
            break
        outs[int(fr.pts)] = (time.monotonic(), fr.to_ndarray(format="bgr24"))
    track.stop()
    executor.shutdown(wait=False, cancel_futures=True)
    return outs, src.t_cap


# --------------------------------------------------------------------------- metrics
def _roi_gray(img: np.ndarray, roi: tuple[int, int, int, int], size: int = 160) -> np.ndarray:
    x0, y0, x1, y1 = roi
    return cv2.resize(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (size, size)).astype(np.float32)


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = (11, 11)
    mu_a, mu_b = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    s_aa = cv2.GaussianBlur(a * a, k, 1.5) - mu_a * mu_a
    s_bb = cv2.GaussianBlur(b * b, k, 1.5) - mu_b * mu_b
    s_ab = cv2.GaussianBlur(a * b, k, 1.5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2))
    return float(m.mean())


def _lap_var(g: np.ndarray) -> float:
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def _eye_hp(img: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    g = _roi_gray(img, roi, 128)
    band = g[int(128 * 0.28) : int(128 * 0.50)]
    return band - cv2.GaussianBlur(band, (0, 0), 2.0)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


class Reference:
    """Clean per-frame synchronous swap: fresh detection, no temporal filter/reprojection/expression hack."""

    def __init__(self, pipe: Any, scene: Scene, emb: np.ndarray, opts: dict[str, Any]) -> None:
        self.pipe, self.scene, self.emb, self.opts = pipe, scene, emb, opts
        self.cache: dict[int, np.ndarray] = {}

    def get(self, i: int) -> np.ndarray:
        if i in self.cache:
            return self.cache[i]
        frame = self.scene.frames[i]
        faces = self.pipe.analyzer.detect(frame)
        if not faces:
            self.cache[i] = frame
            return frame
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        fake, mask, _t, affine = self.pipe.swapper.swap_crop(frame, f.kps, self.emb)
        with _patched(alignment, "_restore_gaze_and_mouth_expression", lambda s, t, a, mouth_mask: s):
            out = alignment.paste_back(
                frame, fake, affine,
                color_match=self.opts.get("color_match", True),
                color_match_mode=self.opts.get("color_match_mode", "lab"),
                mouth_mask=False, swap_opacity=1.0,
                enhance_strength=self.opts.get("enhance_strength", 0.35),
                mask_blur=self.opts.get("mask_blur", 0.3), face_scale=1.0, model_mask=mask,
            )
        self.cache[i] = out
        return out


def evaluate(
    scene: Scene, outs: dict[int, tuple[float, np.ndarray]], t_cap: dict[int, float],
    analyzer: Any, src_emb: np.ndarray, ref: Reference,
) -> dict[str, dict[str, float]]:
    res: dict[str, dict[str, float]] = {}
    for seg in ("static", "slow", "fast"):
        idx = [i for i in sorted(outs) if scene.seg_of[i] == seg]
        if not idx:
            res[seg] = {}
            continue
        lat, nme, ids, ssim, sharp, leak, flick = [], [], [], [], [], [], []
        miss = 0
        prev: int | None = None
        for i in idx:
            t_out, out = outs[i]
            lat.append((t_out - t_cap[i]) * 1000.0)
            gt = scene.gt_kps(i)
            iod = float(np.linalg.norm(gt[0] - gt[1]))
            faces = analyzer.detect(out)
            if faces:
                f = min(faces, key=lambda x: float(np.linalg.norm(x.kps.mean(0) - gt.mean(0))))
                nme.append(float(np.mean(np.linalg.norm(f.kps - gt, axis=1))) / iod * 100.0)
                e = analyzer.extract_embedding(out, f.kps)
                ids.append(float(np.dot(e, src_emb) / (np.linalg.norm(e) * np.linalg.norm(src_emb) + 1e-6)))
            else:
                miss += 1
            roi = scene.gt_roi(i)
            r = ref.get(i)
            go, gr = _roi_gray(out, roi), _roi_gray(r, roi)
            ssim.append(_ssim(go, gr))
            sharp.append(_lap_var(go) / max(_lap_var(gr), 1e-6))
            tgt = scene.frames[i]
            leak.append(_ncc(_eye_hp(out, roi), _eye_hp(tgt, roi)) - _ncc(_eye_hp(r, roi), _eye_hp(tgt, roi)))
            if seg == "static" and prev is not None and i == prev + 1:
                d_out = float(np.abs(_roi_gray(out, roi) - _roi_gray(outs[prev][1], roi)).mean())
                d_ref = float(np.abs(gr - _roi_gray(ref.get(prev), roi)).mean())
                flick.append(d_out / max(d_ref, 1e-3))
            prev = i
        n_seg = sum(1 for s in scene.seg_of if s == seg)
        dur = n_seg / FPS
        res[seg] = {
            "out_fps": len(idx) / dur,
            "lat_p50": float(np.percentile(lat, 50)),
            "lat_p95": float(np.percentile(lat, 95)),
            "nme": float(np.mean(nme)) if nme else float("nan"),
            "nme_p95": float(np.percentile(nme, 95)) if nme else float("nan"),
            "miss": float(miss),
            "id": float(np.mean(ids)) if ids else float("nan"),
            "ssim": float(np.mean(ssim)),
            "sharp": float(np.mean(sharp)),
            "leak": float(np.mean(leak)),
            "flick": float(np.mean(flick)) if flick else float("nan"),
        }
    return res


def montage(scene: Scene, outs: dict[int, tuple[float, np.ndarray]], ref: Reference, path: Path) -> None:
    fast = [i for i in sorted(outs) if scene.seg_of[i] == "fast"]
    stat = [i for i in sorted(outs) if scene.seg_of[i] == "static"]
    picks = (stat[len(stat) // 2 : len(stat) // 2 + 1] + fast[3 :: max(1, len(fast) // 3)][:3])[:4]
    rows = []
    for i in picks:
        roi = scene.gt_roi(i, 1.9)
        tiles = [cv2.resize(im[roi[1] : roi[3], roi[0] : roi[2]], (240, 240)) for im in (scene.frames[i], ref.get(i), outs[i][1])]
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows))


# --------------------------------------------------------------------------- config patching
@contextlib.contextmanager
def _patched(obj: Any, name: str, value: Any) -> Iterator[None]:
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def apply_config(cfg: dict[str, Any]) -> Iterator[None]:
    with contextlib.ExitStack() as st:
        if cfg.get("reproject") is False:
            st.enter_context(_patched(pl.FacePipeline, "has_live_artifact", lambda self: False))
        if cfg.get("expression") is False:
            st.enter_context(
                _patched(alignment, "_restore_gaze_and_mouth_expression", lambda s, t, a, mouth_mask: s)
            )
        if cfg.get("euro") is not None:
            kw = cfg["euro"]

            def _init(self: Any, alpha: float = 0.65, _kw: dict = kw) -> None:
                self._alpha = alpha
                self._prev_bbox = None
                self._one_euro = pl.OneEuroLandmarkFilter(**_kw)

            st.enter_context(_patched(pl.LargestSmoothTracker, "__init__", _init))
        yield


CONFIGS: dict[str, dict[str, Any]] = {
    "A_current": {},
    "B_no_reproject": {"reproject": False},
    "C_B+no_expr": {"reproject": False, "expression": False},
    "D_C+raw_kps": {"reproject": False, "expression": False, "euro": {"min_cutoff": 1e3, "beta": 0.0}},
    "E_C+euro_std": {
        "reproject": False, "expression": False,
        "euro": {"min_cutoff": 1.5, "beta": 8.0, "d_cutoff": 1.0, "speed_deadzone": 0.0},
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="all")
    ap.add_argument("--target", default="assets/presets/target_02.webp")
    ap.add_argument("--source", default="assets/presets/source_02.webp")
    ap.add_argument("--out-dir", default="/tmp/vw_eval")
    ap.add_argument("--detect-interval", type=int, default=2)
    ap.add_argument("--check-gates", action="store_true", help="Exit non-zero if A_current fails quality gates")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = ModelRegistry()
    pipe0 = pl.FacePipeline.from_registry(reg, prefer_fast_enhancer=True, live_mode=True)
    analyzer = pipe0.analyzer
    simg = cv2.imread(str(ROOT / args.source))
    sf = max(analyzer.detect(simg), key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    src_emb = analyzer.extract_embedding(simg, sf.kps)
    scene = Scene(analyzer, ROOT / args.target)
    opts = {
        "enhance_strength": 0.35, "color_match": True, "color_match_mode": "lab", "mouth_mask": False,
        "swap_opacity": 1.0, "detect_interval": args.detect_interval, "mask_blur": 0.3, "face_scale": 1.0,
        "use_occluder": True,
    }
    ref = Reference(pipe0, scene, src_emb, opts)
    names = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    allres: dict[str, Any] = {}
    for name in names:
        cfg = CONFIGS[name]
        with apply_config(cfg):
            outs, t_cap = asyncio.run(
                run_stream(lambda: pl.FacePipeline.from_registry(reg, prefer_fast_enhancer=True, live_mode=True), scene, src_emb, opts)
            )
            res = evaluate(scene, outs, t_cap, analyzer, src_emb, ref)
        allres[name] = res
        montage(scene, outs, ref, out_dir / f"{name}.png")
        print(f"\n=== {name} ===  {cfg}")
        for seg, m in res.items():
            print(f"  {seg:6s} " + " ".join(f"{k}={v:.3f}" if abs(v) < 100 else f"{k}={v:.0f}" for k, v in m.items()))
    (out_dir / "results.json").write_text(json.dumps(allres, indent=2))
    if args.check_gates and "A_current" in allres:
        cur = allres["A_current"]
        failures: list[str] = []
        if cur["static"]["leak"] > 0.02:
            failures.append(f"static.leak={cur['static']['leak']:.3f} > 0.02")
        if cur["static"]["id"] < 0.68:
            failures.append(f"static.id={cur['static']['id']:.3f} < 0.68")
        if cur["fast"]["nme"] > 4.5:
            failures.append(f"fast.nme={cur['fast']['nme']:.2f}% > 4.5%")
        if cur["fast"]["nme_p95"] > 6.5:
            failures.append(f"fast.nme_p95={cur['fast']['nme_p95']:.2f}% > 6.5%")
        if cur["fast"]["ssim"] < 0.95:
            failures.append(f"fast.ssim={cur['fast']['ssim']:.3f} < 0.95")
        if cur["fast"]["sharp"] < 0.90:
            failures.append(f"fast.sharp={cur['fast']['sharp']:.3f} < 0.90")
        if failures:
            print("\nQUALITY GATES FAILED:\n  - " + "\n  - ".join(failures))
            sys.exit(1)
        print("\nALL QUALITY GATES PASSED!")


if __name__ == "__main__":
    main()
