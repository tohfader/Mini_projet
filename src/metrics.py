import numpy as np


def iou(b1: list[float], b2: list[float]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_metrics(preds: list[dict], gts: list[dict], iou_thresh: float = 0.5) -> dict:
    """preds: {image_id, class_id, score, bbox[x1,y1,x2,y2]}
       gts  : {image_id, class_id, bbox[x1,y1,x2,y2]}
    mAP@iou_thresh بأسلوب VOC (all-point). المطابقة جشعة حسب الثقة،
    وكل تنبؤ يُطابَق مع أفضل صندوق حقيقي *غير مستعمل* بعد."""
    classes = sorted({g["class_id"] for g in gts})
    aps, per_class = [], {}
    tp_total = fp_total = 0

    for cid in classes:
        c_preds = sorted((p for p in preds if p["class_id"] == cid),
                         key=lambda x: x["score"], reverse=True)
        c_gts = [g for g in gts if g["class_id"] == cid]
        if not c_gts:
            continue

        gts_by_img: dict = {}
        for idx, g in enumerate(c_gts):
            gts_by_img.setdefault(g["image_id"], []).append((idx, g))

        matched = set()
        tp = np.zeros(len(c_preds))
        fp = np.zeros(len(c_preds))

        for i, p in enumerate(c_preds):
            best_iou, best_idx = 0.0, -1
            for idx, g in gts_by_img.get(p["image_id"], []):
                if idx in matched:
                    continue
                val = iou(p["bbox"], g["bbox"])
                if val > best_iou:
                    best_iou, best_idx = val, idx
            if best_idx >= 0 and best_iou >= iou_thresh:
                tp[i] = 1.0
                matched.add(best_idx)
            else:
                fp[i] = 1.0

        tp_total += int(tp.sum())
        fp_total += int(fp.sum())

        cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
        rec = cum_tp / len(c_gts)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx_ = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx_ + 1] - mrec[idx_]) * mpre[idx_ + 1]))
        aps.append(ap)
        per_class[cid] = round(ap, 4)

    return {
        "mAP@0.5": round(float(np.mean(aps)) if aps else 0.0, 4),
        "recall": round(tp_total / max(len(gts), 1), 4),
        "false_positives": fp_total,
        "per_class_AP": per_class,
    }