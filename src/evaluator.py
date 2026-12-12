from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.enhance import enhance_image
from src.metrics import compute_metrics

# أرقام فئات COCO (التي يُخرجها YOLOv8) -> أرقام فئات ExDark (الترتيب الأبجدي 0..11)
# Bicycle0 Boat1 Bottle2 Bus3 Car4 Cat5 Chair6 Cup7 Dog8 Motorbike9 People10 Table11
COCO_TO_EX = {1: 0, 8: 1, 39: 2, 5: 3, 2: 4, 15: 5, 56: 6, 41: 7, 16: 8, 3: 9, 0: 10, 60: 11}


def load_split_rows(split_csv: Path) -> List[Dict[str, str]]:
    with split_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_yolo_gt(label_path: Path, img_w: int, img_h: int):
    """يقرأ تسميات YOLO المطبَّعة (cls cx cy w h) ويعيد (cls, x1, y1, x2, y2) بالبكسل."""
    boxes = []
    if not str(label_path) or str(label_path) == "." or not label_path.is_file():
        return boxes
    with label_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:])
            except ValueError:
                continue
            boxes.append((
                cls_id,
                (cx - w / 2.0) * img_w,
                (cy - h / 2.0) * img_h,
                (cx + w / 2.0) * img_w,
                (cy + h / 2.0) * img_h,
            ))
    return boxes


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_mode(
    model,
    rows: List[Dict[str, str]],
    mode: str,
    cfg: dict,
    override_params: Dict[str, float] | None = None,
    progress_every: int = 50,
) -> Dict[str, str]:
    local_cfg = {
        "baselines": {
            "clahe": dict(cfg["baselines"]["clahe"]),
            "gamma": dict(cfg["baselines"]["gamma"]),
        },
        "proposed": dict(cfg["proposed"]),
    }
    if override_params:
        if "gamma_value" in override_params:
            local_cfg["baselines"]["gamma"]["gamma_value"] = override_params["gamma_value"]
        if "clip_limit" in override_params:
            local_cfg["baselines"]["clahe"]["clip_limit"] = override_params["clip_limit"]
        if "target_mean_luma" in override_params:
            local_cfg["proposed"]["target_mean_luma"] = override_params["target_mean_luma"]

    d = cfg["detector"]
    conf_th = float(d["conf_threshold"])          # يُنصح 0.01 لحساب mAP
    iou_th = float(d["iou_threshold"])
    imgsz = int(d["imgsz"])
    device = str(d["device"])
    report_conf = float(d.get("report_conf", 0.25))  # عتبة precision/recall

    # استدلال تسخين حتى لا يتشوّه قياس الزمن
    model.predict(source=np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz,
                  device=device, verbose=False)

    enh_ms = det_ms = 0.0
    total_detections = 0          # بعد استبعاد الفئات خارج ExDark
    total_gt_boxes = 0
    tp_rep = fp_rep = 0           # عند report_conf
    confidences: List[float] = []
    all_preds: List[dict] = []
    all_gts: List[dict] = []
    img_stratum: Dict[str, str] = {}
    stratum_dets = {"low": [0, 0], "medium": [0, 0], "high": [0, 0]}   # [images, detections]
    valid_images = 0

    for n, row in enumerate(rows, 1):
        bgr = cv2.imread(str(Path(row["image_path"])), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        valid_images += 1
        img_id = row.get("sample_id", str(n))
        stratum = row.get("illumination_stratum", "medium")
        if stratum not in stratum_dets:
            stratum = "medium"
        img_stratum[img_id] = stratum
        stratum_dets[stratum][0] += 1

        h, w, _ = bgr.shape
        gt_boxes = load_yolo_gt(Path(row.get("annotation_path", "")), w, h)
        total_gt_boxes += len(gt_boxes)
        all_gts += [{"image_id": img_id, "class_id": g[0], "bbox": list(g[1:])} for g in gt_boxes]

        t0 = time.perf_counter()
        enhanced = enhance_image(bgr, mode=mode, cfg=local_cfg)
        t1 = time.perf_counter()
        results = model.predict(source=enhanced, conf=conf_th, iou=iou_th,
                                imgsz=imgsz, device=device, verbose=False)
        t2 = time.perf_counter()
        enh_ms += (t1 - t0) * 1000.0
        det_ms += (t2 - t1) * 1000.0

        preds: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        if results and results[0].boxes is not None:
            b = results[0].boxes
            for box, cls_v, conf_v in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
                c = int(cls_v)
                if c not in COCO_TO_EX:
                    continue                      # تجاهل فئات COCO غير الموجودة في ExDark
                preds.append((COCO_TO_EX[c], float(conf_v),
                              (float(box[0]), float(box[1]), float(box[2]), float(box[3]))))
                confidences.append(float(conf_v))

        total_detections += len(preds)
        stratum_dets[stratum][1] += len(preds)
        all_preds += [{"image_id": img_id, "class_id": c, "score": s, "bbox": list(bx)} for c, s, bx in preds]

        # TP/FP عند report_conf فقط (للـ precision/recall)
        matched_gt = set()
        for p_cls, p_conf, p_box in sorted(preds, key=lambda x: x[1], reverse=True):
            if p_conf < report_conf:
                continue
            best_iou, best_idx = 0.0, -1
            for idx, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                if idx in matched_gt or g_cls != p_cls:
                    continue
                v = compute_iou(p_box, (gx1, gy1, gx2, gy2))
                if v > best_iou:
                    best_iou, best_idx = v, idx
            if best_idx >= 0 and best_iou >= 0.5:
                matched_gt.add(best_idx)
                tp_rep += 1
            else:
                fp_rep += 1

        if progress_every and n % progress_every == 0:
            print(f"[{mode}] {n}/{len(rows)}", flush=True)

    m = compute_metrics(all_preds, all_gts)
    strat_map = {}
    for s in ("low", "medium", "high"):
        ids = {i for i, v in img_stratum.items() if v == s}
        sub_g = [g for g in all_gts if g["image_id"] in ids]
        sub_p = [p for p in all_preds if p["image_id"] in ids]
        strat_map[s] = compute_metrics(sub_p, sub_g)["mAP@0.5"] if sub_g else float("nan")

    vi = max(valid_images, 1)
    precision = tp_rep / (tp_rep + fp_rep) if (tp_rep + fp_rep) > 0 else 0.0
    recall = tp_rep / total_gt_boxes if total_gt_boxes > 0 else 0.0

    def dpi(k: str) -> float:
        imgs, dets = stratum_dets[k]
        return dets / imgs if imgs else 0.0

    return {
        "mode": mode,
        "images_evaluated": str(valid_images),
        "gt_boxes": str(total_gt_boxes),
        "total_detections": str(total_detections),
        "mAP@0.5": f"{m['mAP@0.5']:.4f}",
        "precision_at_0_5": f"{precision:.4f}" if total_gt_boxes else "N/A",
        "recall_at_0_5": f"{recall:.4f}" if total_gt_boxes else "N/A",
        "report_conf": f"{report_conf}",
        "false_positives": str(fp_rep),
        "mean_confidence": f"{(float(np.mean(confidences)) if confidences else 0.0):.4f}",
        "latency_enhance_ms": f"{enh_ms / vi:.2f}",
        "latency_detect_ms": f"{det_ms / vi:.2f}",
        "latency_ms_per_image": f"{(enh_ms + det_ms) / vi:.2f}",
        "mAP_low": f"{strat_map['low']:.4f}",
        "mAP_medium": f"{strat_map['medium']:.4f}",
        "mAP_high": f"{strat_map['high']:.4f}",
        "low_luma_dets_per_img": f"{dpi('low'):.3f}",
        "medium_luma_dets_per_img": f"{dpi('medium'):.3f}",
        "high_luma_dets_per_img": f"{dpi('high'):.3f}",
    }


def save_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)