from pathlib import Path
import numpy as np
import yaml

from src.enhance import compute_adaptive_params, compute_mean_luma, enhance_image


def test_adaptive_params_monotonic_with_darkness() -> None:
    dark_gamma, dark_clip = compute_adaptive_params(mean_luma=25.0, target_luma=110.0)
    bright_gamma, bright_clip = compute_adaptive_params(mean_luma=95.0, target_luma=110.0)
    assert dark_gamma < bright_gamma
    assert dark_clip > bright_clip


def test_enhance_modes_shape_and_dtype() -> None:
    cfg = yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf-8"))
    dummy = np.full((64, 64, 3), 30, dtype=np.uint8)
    assert 25.0 <= compute_mean_luma(dummy) <= 35.0

    for mode in ("raw", "fixed_clahe", "fixed_gamma", "adaptive"):
        out = enhance_image(dummy, mode=mode, cfg=cfg)
        assert out.shape == dummy.shape
        assert out.dtype == np.uint8