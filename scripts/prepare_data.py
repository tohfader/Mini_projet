from __future__ import annotations

import argparse
import csv
import hashlib
import random
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_image_luma(image_path: Path) -> Tuple[float, int, int]:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"تعذر قراءة الصورة: {image_path}")
    h, w, _ = img.shape
    # حساب السطوع المدرك BT.601
    b, g, r = cv2.split(img.astype(np.float32))
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    return float(np.mean(luma)), w, h


def classify_illumination(mean_luma: float, low_th: float, high_th: float) -> str:
    if mean_luma < low_th:
        return "low"
    if mean_luma > high_th:
        return "high"
    return "medium"


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def find_annotation_file(annotations_dir: Path, image_path: Path, raw_dir: Path) -> Path | None:
    rel = image_path.relative_to(raw_dir)
    candidates = [
        annotations_dir / rel.with_suffix(".txt"),
        annotations_dir / f"{image_path.name}.txt",
        annotations_dir / rel.parent / f"{image_path.name}.txt",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def count_boxes(ann_path: Path | None) -> int:
    if ann_path is None:
        return 0
    count = 0
    with ann_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5 and not parts[0].startswith("%"):
                count += 1
    return count


def write_data_sources_csv(cfg: dict, docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_file = docs_dir / "data_sources.csv"
    ds = cfg["dataset"]
    fieldnames = [
        "source_name",
        "official_url",
        "authors",
        "year",
        "task",
        "license_checked",
        "access_date",
        "access_restrictions",
        "used_for",
        "notes",
    ]
    row = {
        "source_name": ds["source_name"],
        "official_url": ds["official_url"],
        "authors": ds["authors"],
        "year": ds["year"],
        "task": "low-light object detection",
        "license_checked": ds["license_checked"],
        "access_date": date.today().isoformat(),
        "access_restrictions": ds["access_restrictions"],
        "used_for": "benchmark",
        "notes": "Extracted locally from Kaggle; keep large raw files out of Git if restricted.",
    }
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def collect_records(cfg: dict) -> List[Dict[str, str]]:
    raw_dir = Path(cfg["paths"]["raw_dataset_dir"])
    ann_dir = Path(cfg["paths"]["annotations_dir"])
    low_th = float(cfg["illumination"]["low_threshold"])
    high_th = float(cfg["illumination"]["high_threshold"])
    version = str(cfg["dataset"]["version"])

    if not raw_dir.exists():
        raise FileNotFoundError(f"مجلد البيانات غير موجود: {raw_dir}")

    records: List[Dict[str, str]] = []
    image_files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for idx, img_path in enumerate(image_files, start=1):
        try:
            mean_luma, w, h = compute_image_luma(img_path)
        except ValueError:
            continue

        ann_path = find_annotation_file(ann_dir, img_path, raw_dir)
        # في ExDark غالباً يكون اسم المجلد الفرعي هو اسم الفئة
        category = img_path.parent.name if img_path.parent != raw_dir else "unknown"
        illum_stratum = classify_illumination(mean_luma, low_th, high_th)
        box_count = count_boxes(ann_path)

        records.append(
            {
                "sample_id": f"img_{idx:05d}",
                "file_hash": file_md5(img_path),
                "image_path": img_path.as_posix(),
                "annotation_path": ann_path.as_posix() if ann_path else "",
                "category": category,
                "width": str(w),
                "height": str(h),
                "mean_luma": f"{mean_luma:.4f}",
                "illumination_stratum": illum_stratum,
                "box_count": str(box_count),
                "source": cfg["dataset"]["source_name"],
                "version": version,
            }
        )

    return records


def save_manifest_and_splits(cfg: dict, records: List[Dict[str, str]]) -> None:
    out_dir = Path(cfg["paths"]["output_data_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["project"]["seed"])
    ratios = cfg["dataset"]["split_ratios"]
    train_r = float(ratios["train"])
    val_r = float(ratios["val"])

    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_r)
    n_val = int(n_total * val_r)

    for i, rec in enumerate(shuffled):
        if i < n_train:
            rec["split"] = "train"
        elif i < n_train + n_val:
            rec["split"] = "val"
        else:
            rec["split"] = "test"

    fieldnames = [
        "sample_id",
        "file_hash",
        "image_path",
        "annotation_path",
        "category",
        "width",
        "height",
        "mean_luma",
        "illumination_stratum",
        "box_count",
        "source",
        "version",
        "split",
    ]

    manifest_path = out_dir / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(shuffled)

    for split_name in ("train", "val", "test"):
        split_rows = [r for r in shuffled if r["split"] == split_name]
        split_path = splits_dir / f"{split_name}.csv"
        with split_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare manifest, illumination strata, and splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    write_data_sources_csv(cfg, Path(cfg["paths"]["docs_dir"]))
    records = collect_records(cfg)
    if not records:
        raise RuntimeError("لم يتم العثور على صور صالحة للفحص.")
    save_manifest_and_splits(cfg, records)
    print(f"تم تجهيز {len(records)} صورة وحفظ التقسيمات في {cfg['paths']['splits_dir']}")


if __name__ == "__main__":
    main()