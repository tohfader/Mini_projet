from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_mean_luma(bgr_image: np.ndarray) -> float:
    b, g, r = cv2.split(bgr_image.astype(np.float32))
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    return float(np.mean(luma))


def apply_gamma(bgr_image: np.ndarray, gamma: float) -> np.ndarray:
    """out = in ** gamma  (على المجال [0,1]).
    gamma < 1  => تفتيح الصورة (رفع الظلال)
    gamma > 1  => تغميق الصورة
    gamma = 1  => بدون تغيير
    (هذا هو التصحيح: النسخة القديمة كانت تستعمل 1/gamma فتعكس الاتجاه)."""
    gamma = max(0.05, float(gamma))
    table = np.array(
        [((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)],
        dtype=np.uint8,
    )
    return cv2.LUT(bgr_image, table)


def apply_clahe(bgr_image: np.ndarray, clip_limit: float, tile_grid: Tuple[int, int]) -> np.ndarray:
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def compute_adaptive_params(
    mean_luma: float,
    target_luma: float = 110.0,
    min_gamma: float = 0.35,
    max_gamma: float = 1.20,
    min_clip: float = 1.0,
    max_clip: float = 4.0,
) -> Tuple[float, float]:
    """يعيد (gamma, clip_limit) من إحصاءة الإضاءة فقط (بلا تسميات).
    صورة مظلمة (mean_luma << target) => gamma أصغر من 1 => تفتيح."""
    safe_luma = max(mean_luma, 1.0)
    ratio = safe_luma / max(target_luma, 1.0)
    gamma = float(np.clip(ratio ** 0.65, min_gamma, max_gamma))

    darkness_factor = float(np.clip((target_luma - safe_luma) / target_luma, 0.0, 1.0))
    clip_limit = min_clip + darkness_factor * (max_clip - min_clip)
    return gamma, float(clip_limit)


def enhance_image(bgr_image: np.ndarray, mode: str, cfg: dict) -> np.ndarray:
    if mode == "raw":
        return bgr_image

    if mode == "fixed_clahe":
        b_cfg = cfg["baselines"]["clahe"]
        grid = tuple(int(x) for x in b_cfg["tile_grid_size"])
        return apply_clahe(bgr_image, float(b_cfg["clip_limit"]), (grid[0], grid[1]))

    if mode == "fixed_gamma":
        # gamma_value يجب أن يكون < 1 للتفتيح (مثلاً 0.6)
        gamma_val = float(cfg["baselines"]["gamma"]["gamma_value"])
        return apply_gamma(bgr_image, gamma_val)

    if mode == "adaptive":
        p_cfg = cfg["proposed"]
        b_cfg = cfg["baselines"]["clahe"]
        grid = tuple(int(x) for x in b_cfg["tile_grid_size"])
        luma = compute_mean_luma(bgr_image)
        gamma, clip_limit = compute_adaptive_params(
            mean_luma=luma,
            target_luma=float(p_cfg["target_mean_luma"]),
            min_gamma=float(p_cfg["min_gamma"]),
            max_gamma=float(p_cfg["max_gamma"]),
            min_clip=float(p_cfg["min_clahe_clip"]),
            max_clip=float(p_cfg["max_clahe_clip"]),
        )
        gamma_img = apply_gamma(bgr_image, gamma)
        return apply_clahe(gamma_img, clip_limit, (grid[0], grid[1]))

    raise ValueError(f"وضع تحسين غير معروف: {mode}")
