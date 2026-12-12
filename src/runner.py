import json
from pathlib import Path
import cv2
import numpy as np

from src.detector import Detector, load_gts
from src.enhance import enhance_image, mean_brightness
from src.metrics import compute_metrics


def brightness_stratum(b: float, low_t: float, high_t: float) -> str:
    if b < low_t:
        return "low"
    if b <= high_t:
        return "medium"
    return "high"


def find_label_path(img_path: Path) -> Path:
    parts = list(img_path.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        return Path(*parts).with_suffix(".txt")
    return img_path.with_suffix(".txt")


def run_experiment(cfg: dict, method_name: str, split: str = "test", seed: int = 42, root: Path = Path(".")) -> dict:
    np.random.seed(seed)
    data_cfg = cfg["data"]
    det_cfg = cfg["detector"]
    method_cfg = cfg["methods"][method_name]

    low_t = float(data_cfg.get("low_thresh", 0.25))
    high_t = float(data_cfg.get("high_thresh", 0.55))
    iou_t = float(det_cfg.get("iou", 0.50))

    split_file = root / data_cfg["splits_dir"] / f"{split}.jsonl"
    records = [json.loads(line) for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    detector = Detector(det_cfg, imgsz=int(data_cfg.get("imgsz", 640)))

    all_preds, all_gts, times = [], [], []
    by_s_preds = {"low": [], "medium": [], "high": []}
    by_s_gts = {"low": [], "medium": [], "high": []}
    by_s_times = {"low": [], "medium": [], "high": []}

    for i, rec in enumerate(records):
        img_path = root / rec["image_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        img_id = rec.get("image_id", f"{split}_{i:05d}")
        s = brightness_stratum(mean_brightness(img), low_t, high_t)

        t0 = cv2.getTickCount()
        enh = enhance_image(img, method_cfg)
        enh_ms = ((cv2.getTickCount() - t0) / cv2.getTickFrequency()) * 1000.0

        preds, det_ms = detector.predict(enh, img_id)
        lbl_path = root / rec["label_path"] if rec.get("label_path") else find_label_path(img_path)
        gts = load_gts(lbl_path, w, h, img_id)

        total_ms = enh_ms + det_ms
        all_preds.extend(preds)
        all_gts.extend(gts)
        times.append(total_ms)

        by_s_preds[s].extend(preds)
        by_s_gts[s].extend(gts)
        by_s_times[s].append(total_ms)

    overall = compute_metrics(all_preds, all_gts, iou_t)
    overall["latency_ms"] = round(float(np.mean(times)) if times else 0.0, 2)
    overall["n_images"] = len(times)

    strata = {}
    for k in ("low", "medium", "high"):
        m = compute_metrics(by_s_preds[k], by_s_gts[k], iou_t)
        m["latency_ms"] = round(float(np.mean(by_s_times[k])) if by_s_times[k] else 0.0, 2)
        m["n_images"] = len(by_s_times[k])
        strata[k] = m

    return {"method": method_name, "split": split, "seed": seed, "overall": overall, "strata": strata}