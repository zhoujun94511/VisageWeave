"""5-point similarity alignment and feathered paste-back utilities."""

from __future__ import annotations

import functools
from typing import Literal

import cv2
import numpy as np

# Standard InsightFace ArcFace reference landmarks for 112x112
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Standard FFHQ-512 normalized 5-point reference landmarks (used by GFPGAN 1.4 / GPEN / CodeFormer)
FFHQ_512_NORM = np.array(
    [
        [0.37691676, 0.46864664],
        [0.62285697, 0.46912813],
        [0.50123859, 0.61331904],
        [0.39308822, 0.72541100],
        [0.61150205, 0.72490465],
    ],
    dtype=np.float32,
)

AlignTemplate = Literal["arcface_128_v2", "ffhq_512"]


def estimate_norm(
    kps: np.ndarray,
    image_size: int = 112,
    template: AlignTemplate = "arcface_128_v2",
) -> np.ndarray:
    """Estimate 2x3 affine similarity matrix from 5 landmarks to target size."""
    assert kps.shape == (5, 2)
    if template == "ffhq_512":
        dst = FFHQ_512_NORM * float(image_size)
    elif image_size % 128 == 0:
        # InsightFace standard 128x128 / 256x256 crop adds +8 horizontal offset at 112 scale
        diff_x = 8.0 * (float(image_size) / 128.0)
        dst = ARCFACE_DST_112 * (float(image_size) / 128.0)
        dst[:, 0] += diff_x
    else:
        ratio = float(image_size) / 112.0
        dst = ARCFACE_DST_112 * ratio
    matrix, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst, method=cv2.LMEDS)
    if matrix is None:
        matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return matrix.astype(np.float32)


def norm_crop(
    image_bgr: np.ndarray,
    kps: np.ndarray,
    image_size: int = 112,
    template: AlignTemplate = "arcface_128_v2",
) -> tuple[np.ndarray, np.ndarray]:
    """Warp and crop a face to `image_size x image_size`, returning (crop, affine_matrix)."""
    affine = estimate_norm(kps, image_size=image_size, template=template)
    warped = cv2.warpAffine(
        image_bgr,
        affine,
        (image_size, image_size),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, affine


def _apply_detail_enhance(crop_bgr: np.ndarray, strength: float) -> np.ndarray:
    """Halo-free frequency-separated micro-texture boost on swapped face crop."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.01:
        return crop_bgr
    crop_f = crop_bgr.astype(np.float32)
    fine_blur = cv2.GaussianBlur(crop_f, (0, 0), 1.0)
    # Soft-clamp high-frequency residual so skin pores/lashes sharpen without bright jaw/nose halos
    high_freq = np.clip(crop_f - fine_blur, -18.0, 18.0)
    boosted = crop_f + high_freq * (1.15 * s)
    return np.clip(boosted, 0, 255).astype(np.uint8)


def _match_lab_color(
    warped_face: np.ndarray,
    target_bgr: np.ndarray,
    interior_mask: np.ndarray,
    mode: str = "lab",
    apply_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Match swapped face lighting and skin tone to target frame in skin-filtered CIELAB space.

    Statistics are sampled strictly inside ``interior_mask`` (avoiding background/hair bleed),
    while the resulting color transform is applied across the entire ``apply_mask`` feather skirt
    so no rectangular step seam ever appears at the 0.45 contour boundary.
    """
    if not np.any(interior_mask):
        return warped_face
    full_mask = apply_mask if apply_mask is not None and np.any(apply_mask) else interior_mask
    ys, xs = np.where(full_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    roi_interior = interior_mask[y0:y1, x0:x1]
    if not np.any(roi_interior):
        return warped_face

    src_roi = np.clip(warped_face[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    tgt_roi = target_bgr[y0:y1, x0:x1]

    src_lab = cv2.cvtColor(src_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(tgt_roi, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Exclude dark pupils/nostrils/brows and specular glare so statistics reflect true skin tone
    skin_valid = (
        roi_interior
        & (src_lab[:, :, 0] > 22.0)
        & (src_lab[:, :, 0] < 238.0)
        & (tgt_lab[:, :, 0] > 22.0)
        & (tgt_lab[:, :, 0] < 238.0)
    )
    stat_mask = skin_valid if int(np.count_nonzero(skin_valid)) >= 64 else roi_interior

    src_pixels = src_lab[stat_mask]
    tgt_pixels = tgt_lab[stat_mask]
    src_mean = src_pixels.mean(axis=0)
    tgt_mean = tgt_pixels.mean(axis=0)
    src_std = np.maximum(src_pixels.std(axis=0), 1e-3)
    tgt_std = np.maximum(tgt_pixels.std(axis=0), 1e-3)

    if mode == "reinhard":
        scale = np.clip(tgt_std / src_std, 0.65, 1.45)
        matched_lab = (src_lab - src_mean) * scale + tgt_mean
    elif mode == "hist":
        matched_lab = src_lab.copy()
        for ch in range(3):
            s_p = np.percentile(src_pixels[:, ch], [5, 50, 95])
            t_p = np.percentile(tgt_pixels[:, ch], [5, 50, 95])
            s_span = max(float(s_p[2] - s_p[0]), 1.0)
            t_span = max(float(t_p[2] - t_p[0]), 1.0)
            gain = float(np.clip(t_span / s_span, 0.7, 1.4))
            matched_lab[:, :, ch] = (src_lab[:, :, ch] - s_p[1]) * gain + t_p[1]
    else:
        # Studio-grade LAB skin lock: 94% A/B chrominance + 92% L lighting match + gentle 50% contrast
        scale = 1.0 + 0.50 * (np.clip(tgt_std / src_std, 0.70, 1.38) - 1.0)
        mean_weights = np.array([0.92, 0.94, 0.94], dtype=np.float32)
        matched_lab = (src_lab - src_mean) * scale + src_mean + (tgt_mean - src_mean) * mean_weights

    # 3-channel mask-normalized directional relighting (4x downsampled blur for ~8x speedup)
    roi_h_sz, roi_w_sz = matched_lab.shape[:2]
    if roi_h_sz >= 32 and roi_w_sz >= 32:
        ds_w = max(16, roi_w_sz // 4)
        ds_h = max(16, roi_h_sz // 4)
        illum_sigma = max(2.5, float(max(ds_h, ds_w)) * 0.13)
        w_ds = cv2.resize(roi_interior.astype(np.float32), (ds_w, ds_h), interpolation=cv2.INTER_AREA)
        w_blur = np.maximum(cv2.GaussianBlur(w_ds, (0, 0), illum_sigma), 1e-4)
        tgt_ds = cv2.resize(tgt_lab, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
        src_ds = cv2.resize(matched_lab, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
        for ch, strength, clip_lim in ((0, 0.78, 55.0), (1, 0.52, 18.0), (2, 0.52, 18.0)):
            tgt_low = cv2.GaussianBlur(tgt_ds[:, :, ch] * w_ds, (0, 0), illum_sigma) / w_blur
            src_low = cv2.GaussianBlur(src_ds[:, :, ch] * w_ds, (0, 0), illum_sigma) / w_blur
            delta_ds = np.clip(tgt_low - src_low, -clip_lim, clip_lim)
            delta = cv2.resize(delta_ds, (roi_w_sz, roi_h_sz), interpolation=cv2.INTER_LINEAR)
            matched_lab[:, :, ch] = matched_lab[:, :, ch] + delta * strength

        # Zero-ghosting photographic sensor-grain matching (per-call unseeded RNG avoids static fixed-pattern noise)
        tgt_hp = tgt_lab[:, :, 0] - cv2.GaussianBlur(tgt_lab[:, :, 0], (0, 0), 1.4)
        src_hp = matched_lab[:, :, 0] - cv2.GaussianBlur(matched_lab[:, :, 0], (0, 0), 1.4)
        t_grain = float(np.median(np.abs(tgt_hp[roi_interior]))) * 1.4826
        s_grain = float(np.median(np.abs(src_hp[roi_interior]))) * 1.4826
        if t_grain > s_grain * 1.20:
            add_sigma = min(2.4, float(np.sqrt(max(0.0, t_grain * t_grain - s_grain * s_grain))) * 0.45)
            if add_sigma >= 0.35:
                rng = np.random.default_rng()
                grain = rng.normal(0.0, add_sigma, size=(roi_h_sz, roi_w_sz)).astype(np.float32)
                matched_lab[:, :, 0] = matched_lab[:, :, 0] + grain

    matched_lab = np.clip(matched_lab, 0, 255).astype(np.uint8)
    matched_bgr = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR).astype(np.float32)

    warped_face[y0:y1, x0:x1] = matched_bgr
    return warped_face


def estimate_yaw_ratio(kps: np.ndarray, affine: np.ndarray | None = None) -> float:
    """Estimate signed horizontal yaw ratio in [-1, 1] from 5 landmarks (0=frontal, +/-=turned)."""
    pts = np.asarray(kps, dtype=np.float32)
    if pts.shape != (5, 2):
        return 0.0
    if affine is not None:
        a = np.asarray(affine, dtype=np.float32)
        pts = pts @ a[:, :2].T + a[:, 2]
    eye_span = float(pts[1, 0] - pts[0, 0])
    if abs(eye_span) < 1e-3:
        return 0.0
    eye_mid_x = 0.5 * float(pts[0, 0] + pts[1, 0])
    ratio = (float(pts[2, 0]) - eye_mid_x) / abs(eye_span)
    return float(np.clip(ratio, -1.0, 1.0))


@functools.lru_cache(maxsize=64)
def _build_feather_mask(
    up_w: int, up_h: int, mouth_mask: bool, blur_ratio: float = 0.3, yaw_q: float = 0.0
) -> np.ndarray:
    """Build yaw-adaptive anatomical face-shield polygon feather mask."""
    mask = np.zeros((up_h, up_w), dtype=np.float32)
    # 12-point anatomical face shield in ArcFace/FFHQ aligned coordinates
    poly_norm = np.array(
        [
            [0.50, 0.08],  # 0: top forehead center
            [0.72, 0.12],  # 1: right forehead arch
            [0.85, 0.26],  # 2: right temple
            [0.88, 0.48],  # 3: right cheekbone
            [0.83, 0.70],  # 4: right upper jaw
            [0.70, 0.87],  # 5: right chin-jaw taper
            [0.50, 0.94],  # 6: chin tip
            [0.30, 0.87],  # 7: left chin-jaw taper
            [0.17, 0.70],  # 8: left upper jaw
            [0.12, 0.48],  # 9: left cheekbone
            [0.15, 0.26],  # 10: left temple
            [0.28, 0.12],  # 11: left forehead arch
        ],
        dtype=np.float32,
    )
    # On 3/4 & side profiles (|yaw| > 0.12), contract the receding far-side cheek/jaw inward
    # so the mask hugs the real turned silhouette instead of spilling onto hair or background.
    abs_yaw = abs(float(yaw_q))
    if abs_yaw > 0.12:
        shrink = min(0.16, (abs_yaw - 0.12) * 0.28)
        if yaw_q > 0.0:
            # Nose shifted right -> right cheek/jaw is the receding far profile edge
            for idx, weight in ((1, 0.55), (2, 0.90), (3, 1.0), (4, 1.0), (5, 0.75)):
                poly_norm[idx, 0] -= shrink * weight
        else:
            # Nose shifted left -> left cheek/jaw is the receding far profile edge
            for idx, weight in ((11, 0.55), (10, 0.90), (9, 1.0), (8, 1.0), (7, 0.75)):
                poly_norm[idx, 0] += shrink * weight

    pts = np.round(poly_norm * np.array([float(up_w), float(up_h)], dtype=np.float32)).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 1.0)

    if mouth_mask:
        # Only attenuate the inner oral cavity slightly; full lip/teeth articulation is restored
        # seamlessly in CIELAB luminance space so lip skin tone never seams!
        mouth_center = (int(up_w * 0.50), int(up_h * 0.80))
        mouth_axes = (max(10, int(up_w * 0.13)), max(6, int(up_h * 0.065)))
        cv2.ellipse(mask, mouth_center, mouth_axes, 0, 0, 360, 0.35, -1)

    # Increase feather slightly on higher yaw angles to soften profile silhouette transitions
    eff_blur = float(np.clip(blur_ratio + min(0.18, max(0.0, abs_yaw - 0.15) * 0.30), 0.05, 1.0))
    blur_k = max(9, int(up_w * 0.44 * eff_blur) | 1)
    blurred = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
    # Zero a soft outer border band so high mask_blur never produces a hard square crop edge
    pad = max(2, round(min(up_w, up_h) * 0.025))
    border = np.zeros((up_h, up_w), dtype=np.float32)
    border[pad : up_h - pad, pad : up_w - pad] = 1.0
    border = cv2.GaussianBlur(border, (max(5, (pad * 2) | 1), max(5, (pad * 2) | 1)), 0)
    return blurred * border


@functools.lru_cache(maxsize=16)
def _build_native_mask_window(up_w: int, up_h: int, mouth_mask: bool, blur_ratio: float = 0.3) -> np.ndarray:
    """Wide soft outer border window when a swapper provides its own learned neural face mask."""
    win = np.zeros((up_h, up_w), dtype=np.float32)
    mx = max(6, int(up_w * 0.05))
    my = max(6, int(up_h * 0.05))
    win[my : up_h - my, mx : up_w - mx] = 1.0
    if mouth_mask:
        mouth_center = (int(up_w * 0.50), int(up_h * 0.80))
        mouth_axes = (max(10, int(up_w * 0.13)), max(6, int(up_h * 0.065)))
        cv2.ellipse(win, mouth_center, mouth_axes, 0, 0, 360, 0.35, -1)
    clamped = float(np.clip(blur_ratio, 0.05, 1.0))
    bk = max(9, int(up_w * 0.28 * clamped) | 1)
    return cv2.GaussianBlur(win, (bk, bk), 0)


@functools.lru_cache(maxsize=16)
def _build_mouth_zone(up_w: int, up_h: int) -> np.ndarray:
    """Build soft aligned-crop weight map for mouth articulation transfer."""
    mouth_zone = np.zeros((up_h, up_w), dtype=np.float32)
    cv2.ellipse(
        mouth_zone,
        (int(up_w * 0.50), int(up_h * 0.795)),
        (max(10, int(up_w * 0.18)), max(7, int(up_h * 0.10))),
        0,
        0,
        360,
        1.0,
        -1,
    )
    mk = max(9, (up_w // 14) | 1)
    return cv2.GaussianBlur(mouth_zone, (mk, mk), 0)


def _build_mouth_zone_from_polygon(
    up_w: int,
    up_h: int,
    mouth_polygon: np.ndarray,
    affine_hi: np.ndarray,
) -> np.ndarray | None:
    """Project 68-point lip landmarks (pts[48:68]) into aligned crop space for an exact mouth mask."""
    pts = np.asarray(mouth_polygon, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
        return None
    pts_xy = pts[:, :2]
    pts_crop = pts_xy @ affine_hi[:, :2].T + affine_hi[:, 2]
    if not np.all(np.isfinite(pts_crop)):
        return None
    hull = cv2.convexHull(np.round(pts_crop).astype(np.int32))
    if hull is None or len(hull) < 3:
        return None
    zone = np.zeros((up_h, up_w), dtype=np.float32)
    cv2.fillConvexPoly(zone, hull, 1.0)
    if float(zone.max()) <= 0.0:
        return None
    dilate_k = max(3, int(up_w * 0.025) | 1)
    zone = cv2.dilate(zone, np.ones((dilate_k, dilate_k), dtype=np.uint8), iterations=1)
    mk = max(7, (up_w // 18) | 1)
    return cv2.GaussianBlur(zone, (mk, mk), 0)


def _restore_gaze_and_mouth_expression(
    swapped_hi_bgr: np.ndarray,
    target_bgr: np.ndarray,
    affine_hi: np.ndarray,
    *,
    mouth_mask: bool,
    mouth_polygon: np.ndarray | None = None,
) -> np.ndarray:
    """Transfer seamless LAB lip/teeth luminance articulation when `mouth_mask=True`."""
    if not mouth_mask:
        return swapped_hi_bgr
    up_h, up_w = swapped_hi_bgr.shape[:2]
    tgt_crop = cv2.warpAffine(
        target_bgr,
        affine_hi,
        (up_w, up_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    raw_mouth_zone: np.ndarray | None = None
    if mouth_polygon is not None:
        raw_mouth_zone = _build_mouth_zone_from_polygon(up_w, up_h, mouth_polygon, affine_hi)
    mouth_zone: np.ndarray = (
        raw_mouth_zone if raw_mouth_zone is not None else _build_mouth_zone(up_w, up_h)
    )

    swap_lab = cv2.cvtColor(swapped_hi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(tgt_crop, cv2.COLOR_BGR2LAB).astype(np.float32)

    tgt_l = tgt_lab[:, :, 0]
    swap_l = swap_lab[:, :, 0]
    tgt_l_base = cv2.GaussianBlur(tgt_l, (0, 0), max(4.0, up_w * 0.045))
    swap_l_base = cv2.GaussianBlur(swap_l, (0, 0), max(4.0, up_w * 0.045))
    tgt_mouth_rel = swap_l_base + (tgt_l - tgt_l_base)
    swap_l = (1.0 - mouth_zone * 0.82) * swap_l + (mouth_zone * 0.82) * tgt_mouth_rel
    oral_open = mouth_zone * np.clip(np.abs(tgt_l - tgt_l_base) / 38.0, 0.0, 1.0)
    swap_lab[:, :, 1] = (1.0 - oral_open * 0.55) * swap_lab[:, :, 1] + (oral_open * 0.55) * tgt_lab[:, :, 1]
    swap_lab[:, :, 2] = (1.0 - oral_open * 0.55) * swap_lab[:, :, 2] + (oral_open * 0.55) * tgt_lab[:, :, 2]

    swap_lab[:, :, 0] = np.clip(swap_l, 0.0, 255.0)
    return cv2.cvtColor(swap_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def paste_back(
    target_bgr: np.ndarray,
    swapped_crop_bgr: np.ndarray,
    affine: np.ndarray,
    *,
    color_match: bool = True,
    color_match_mode: str = "lab",
    mouth_mask: bool = False,
    swap_opacity: float = 1.0,
    enhance_strength: float = 0.35,
    mask_blur: float = 0.3,
    face_scale: float = 1.0,
    model_mask: np.ndarray | None = None,
    mouth_polygon: np.ndarray | None = None,
    yaw_ratio: float = 0.0,
    occlusion_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Blend swapped face crop back onto target frame via ROI-scoped 2x Lanczos warp, mask, and LAB color match."""
    h, w = target_bgr.shape[:2]
    crop_h, crop_w = swapped_crop_bgr.shape[:2]

    # 2x Lanczos pre-upscale only for low/mid-res swapper crops (<512); 512px GFPGAN crops stay native
    if crop_w < 512 and crop_h < 512:
        up_w, up_h = crop_w * 2, crop_h * 2
        hi_crop = cv2.resize(swapped_crop_bgr, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
        affine_hi = affine.astype(np.float32).copy()
        affine_hi *= 2.0
    else:
        up_w, up_h = crop_w, crop_h
        hi_crop = swapped_crop_bgr
        affine_hi = affine.astype(np.float32).copy()

    # Restore mouth expression in unscaled aligned crop space BEFORE applying face_scale warp
    hi_crop = _restore_gaze_and_mouth_expression(
        hi_crop,
        target_bgr,
        affine_hi,
        mouth_mask=mouth_mask,
        mouth_polygon=mouth_polygon,
    )

    scale_clamped = float(np.clip(face_scale, 0.90, 1.10))
    inverse = cv2.invertAffineTransform(affine_hi)
    enhanced_crop = _apply_detail_enhance(hi_crop, enhance_strength)
    # Prevent razor-sharp hairline rings when users drag mask_blur to minimum
    blur_quant = round(float(np.clip(max(float(mask_blur), 0.22), 0.18, 1.0)), 2)
    if model_mask is not None and model_mask.ndim == 2:
        win = _build_native_mask_window(up_w, up_h, mouth_mask, blur_quant)
        m_up = cv2.resize(
            np.clip(model_mask.astype(np.float32), 0.0, 1.0),
            (up_w, up_h),
            interpolation=cv2.INTER_LINEAR,
        )
        erode_k = max(3, int(up_w * 0.015) | 1)
        m_up = cv2.erode(m_up, np.ones((erode_k, erode_k), dtype=np.uint8), iterations=1)
        m_blur_k = max(9, int(up_w * 0.22 * blur_quant) | 1)
        m_up = cv2.GaussianBlur(m_up, (m_blur_k, m_blur_k), 0)
        mask = win * m_up
    else:
        yaw_q = round(float(np.clip(yaw_ratio, -0.8, 0.8)) * 20.0) / 20.0
        mask = _build_feather_mask(up_w, up_h, mouth_mask, blur_quant, yaw_q)

    # Apply face_scale as mask coverage scaling (keeping swapped facial geometry 100% locked to target landmarks)
    if abs(scale_clamped - 1.0) > 1e-3:
        cx, cy = up_w * 0.5, up_h * 0.52
        m_scale = np.array(
            [[scale_clamped, 0.0, cx * (1.0 - scale_clamped)], [0.0, scale_clamped, cy * (1.0 - scale_clamped)]],
            dtype=np.float32,
        )
        mask = cv2.warpAffine(
            mask,
            m_scale,
            (up_w, up_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    if occlusion_mask is not None and occlusion_mask.ndim == 2:
        occ_up = cv2.resize(
            np.clip(occlusion_mask.astype(np.float32), 0.0, 1.0),
            (up_w, up_h),
            interpolation=cv2.INTER_LINEAR,
        )
        mask = mask * occ_up

    # Compute tight ROI bounding box in target frame to avoid full-frame warp & blend
    corners = np.array(
        [[0.0, 0.0, 1.0], [float(up_w), 0.0, 1.0], [0.0, float(up_h), 1.0], [float(up_w), float(up_h), 1.0]],
        dtype=np.float32,
    )
    warped_corners = corners @ inverse.T
    rx0 = max(0, int(np.floor(warped_corners[:, 0].min())) - 2)
    ry0 = max(0, int(np.floor(warped_corners[:, 1].min())) - 2)
    rx1 = min(w, int(np.ceil(warped_corners[:, 0].max())) + 2)
    ry1 = min(h, int(np.ceil(warped_corners[:, 1].max())) + 2)
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return target_bgr

    roi_w, roi_h = rx1 - rx0, ry1 - ry0
    roi_inv = inverse.copy()
    roi_inv[0, 2] -= float(rx0)
    roi_inv[1, 2] -= float(ry0)

    warped_face = cv2.warpAffine(
        enhanced_crop.astype(np.float32),
        roi_inv,
        (roi_w, roi_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_mask = cv2.warpAffine(
        mask,
        roi_inv,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    tgt_roi = target_bgr[ry0:ry1, rx0:rx1]
    if color_match:
        interior = warped_mask > 0.45
        feather_any = warped_mask > 1e-3
        warped_face = _match_lab_color(
            warped_face, tgt_roi, interior, mode=color_match_mode, apply_mask=feather_any
        )

    alpha = warped_mask[..., None] * float(np.clip(swap_opacity, 0.0, 1.0))
    blended_roi = alpha * warped_face + (1.0 - alpha) * tgt_roi.astype(np.float32)
    out = target_bgr.copy()
    out[ry0:ry1, rx0:rx1] = np.clip(blended_roi, 0, 255).astype(np.uint8)
    return out
