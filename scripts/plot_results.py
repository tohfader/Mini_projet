from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import yaml


def load_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"ملف النتائج غير موجود: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_float(val: str | None, default: float = 0.0) -> float:
    if val is None or val.strip() in ("", "N/A", "nan", "None"):
        return default
    return float(val)


def plot_main_comparison(results: List[Dict[str, str]], out_dir: Path) -> None:
    modes = [r.get("mode", "") for r in results]
    total_dets = [safe_float(r.get("total_detections")) for r in results]
    mean_conf = [safe_float(r.get("mean_confidence")) for r in results]
    latency = [safe_float(r.get("latency_ms_per_image")) for r in results]

    x = np.arange(len(modes))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("Comparison of Enhancement Modes (Subject 22)", fontsize=13)

    # اللوحة الأولى: إجمالي الكشوفات ومتوسط الثقة
    ax1 = axes[0]
    bars1 = ax1.bar(x - width / 2, total_dets, width, label="Total Detections")
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, rotation=15)
    ax1.set_ylabel("Total Detections")
    ax1.set_title("Detections & Mean Confidence")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax1_twin = ax1.twinx()
    line1 = ax1_twin.plot(x + width / 2, mean_conf, marker="o", linewidth=2, label="Mean Confidence")
    ax1_twin.set_ylabel("Mean Confidence")
    ax1_twin.set_ylim(0.0, max(1.0, max(mean_conf, default=0.5) * 1.15))

    handles = [bars1] + line1
    labels = ["Total Detections", "Mean Confidence"]
    ax1.legend(handles, labels, loc="upper left", fontsize=8)

    # اللوحة الثانية: زمن المعالجة لكل صورة (ms)
    ax2 = axes[1]
    ax2.bar(x, latency, width=0.45)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, rotation=15)
    ax2.set_ylabel("Latency (ms / image)")
    ax2.set_title("Inference + Enhancement Latency")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_dir / "comparison_metrics.png", dpi=200)
    plt.close(fig)


def plot_illumination_strata(results: List[Dict[str, str]], out_dir: Path) -> None:
    modes = [r.get("mode", "") for r in results]
    low_vals = [safe_float(r.get("low_luma_dets_per_img")) for r in results]
    med_vals = [safe_float(r.get("medium_luma_dets_per_img")) for r in results]
    high_vals = [safe_float(r.get("high_luma_dets_per_img")) for r in results]

    x = np.arange(len(modes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width, low_vals, width, label="Low Luma")
    ax.bar(x, med_vals, width, label="Medium Luma")
    ax.bar(x + width, high_vals, width, label="High Luma")

    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=15)
    ax.set_ylabel("Detections per Image")
    ax.set_title("Detections per Image Across Illumination Strata")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_dir / "illumination_strata.png", dpi=200)
    plt.close(fig)


def plot_ablation(ablation_rows: List[Dict[str, str]], out_dir: Path) -> None:
    labels = [r.get("ablation_setting", r.get("mode", "")) for r in ablation_rows]
    dets = [safe_float(r.get("total_detections")) for r in ablation_rows]
    conf = [safe_float(r.get("mean_confidence")) for r in ablation_rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - width / 2, dets, width, label="Total Detections")
    ax2 = ax.twinx()
    ax2.plot(x + width / 2, conf, marker="s", linewidth=2, label="Mean Confidence")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Total Detections")
    ax2.set_ylabel("Mean Confidence")
    ax.set_title("Ablation Study: Enhancement Settings")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_dir / "ablation_study.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot experiment comparison and ablation charts.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_dir = Path(cfg["paths"]["experiments_dir"])
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = load_csv_rows(exp_dir / "results.csv")
    ablation_rows = load_csv_rows(exp_dir / "ablation.csv")

    plot_main_comparison(results, fig_dir)
    plot_illumination_strata(results, fig_dir)
    plot_ablation(ablation_rows, fig_dir)
    print(f"تم حفظ الرسوم البيانية في: {fig_dir}")


if __name__ == "__main__":
    main()