from __future__ import annotations

import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO

from src.evaluator import evaluate_mode, load_split_rows, save_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run raw and fixed enhancement baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split_csv = Path(cfg["paths"]["splits_dir"]) / f"{args.split}.csv"
    rows = load_split_rows(split_csv)
    model = YOLO(cfg["detector"]["model_name"])

    results = []
    for mode in ("raw", "fixed_clahe", "fixed_gamma"):
        metrics = evaluate_mode(model=model, rows=rows, mode=mode, cfg=cfg)
        metrics["split"] = args.split
        results.append(metrics)

    out_path = Path(cfg["paths"]["experiments_dir"]) / f"baselines_{args.split}.csv"
    save_csv(out_path, results)
    print(f"تم حفظ نتائج الخطوط الأساسية في: {out_path}")


if __name__ == "__main__":
    main()