from __future__ import annotations

import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO

from src.evaluator import evaluate_mode, load_split_rows, save_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final comparison and ablation CSVs.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split_csv = Path(cfg["paths"]["splits_dir"]) / f"{args.split}.csv"
    rows = load_split_rows(split_csv)
    model = YOLO(cfg["detector"]["model_name"])
    exp_dir = Path(cfg["paths"]["experiments_dir"])

    # جدول المقارنة الرئيسي
    comparison_rows = []
    for mode in ("raw", "fixed_clahe", "fixed_gamma", "adaptive"):
        res = evaluate_mode(model=model, rows=rows, mode=mode, cfg=cfg)
        res["split"] = args.split
        comparison_rows.append(res)
    save_csv(exp_dir / "results.csv", comparison_rows)

    # جدول التجربة الاستئصالية (Ablation) عبر شدّات وقيم مستهدفة مختلفة
    ablation_rows = []
    for target_luma in (85.0, 110.0, 135.0):
        ab = evaluate_mode(
            model=model,
            rows=rows,
            mode="adaptive",
            cfg=cfg,
            override_params={"target_mean_luma": target_luma},
        )
        ab["ablation_setting"] = f"adaptive_target_luma_{target_luma}"
        ablation_rows.append(ab)

    for gamma_val in (0.45, 0.65, 0.85):
        ab = evaluate_mode(
            model=model,
            rows=rows,
            mode="fixed_gamma",
            cfg=cfg,
            override_params={"gamma_value": gamma_val},
        )
        ab["ablation_setting"] = f"fixed_gamma_{gamma_val}"
        ablation_rows.append(ab)

    save_csv(exp_dir / "ablation.csv", ablation_rows)
    print(f"تم توليد {exp_dir / 'results.csv'} و {exp_dir / 'ablation.csv'}")


if __name__ == "__main__":
    main()