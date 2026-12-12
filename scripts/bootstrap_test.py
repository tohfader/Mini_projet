import argparse, csv, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

MODES = ["raw", "fixed_clahe", "fixed_gamma", "adaptive"]
N_CLS = 12


def match_image(preds, gts, thr=0.5):
    """preds: [(cls, score, box)], gts: [(cls,x1,y1,x2,y2)] -> array (k,3): cls, score, tp."""
    from src.metrics import iou
    out, used = [], set()
    for c, s, b in sorted(preds, key=lambda x: -x[1]):
        best, bi = 0.0, -1
        for i, g in enumerate(gts):
            if i in used or g[0] != c:
                continue
            v = iou(list(b), list(g[1:]))
            if v > best:
                best, bi = v, i
        tp = 1.0 if (bi >= 0 and best >= thr) else 0.0
        if tp:
            used.add(bi)
        out.append((c, s, tp))
    return np.array(out, float).reshape(-1, 3)


def run_inference(cfg, rows, cache):
    import cv2
    from ultralytics import YOLO
    from src.enhance import enhance_image
    from src.evaluator import COCO_TO_EX, load_yolo_gt
    d = cfg["detector"]
    model = YOLO(d.get("model_name") or d.get("weights", "yolov8n.pt"))
    model.predict(source=np.zeros((d["imgsz"],) * 2 + (3,), np.uint8), imgsz=int(d["imgsz"]),
                  device=str(d["device"]), verbose=False)
    data = {"ids": [r.get("sample_id", str(i)) for i, r in enumerate(rows)],
            "strata": [r.get("illumination_stratum", "medium") for r in rows]}
    for mode in MODES:
        dets, ngt = [], []
        t0 = time.time()
        for n, r in enumerate(rows, 1):
            bgr = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
            h, w, _ = bgr.shape
            gts = load_yolo_gt(Path(r.get("annotation_path", "")), w, h)
            res = model.predict(source=enhance_image(bgr, mode, cfg), conf=float(d["conf_threshold"]),
                                iou=float(d["iou_threshold"]), imgsz=int(d["imgsz"]),
                                device=str(d["device"]), verbose=False)
            preds = []
            if res and res[0].boxes is not None:
                b = res[0].boxes
                for box, c, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
                    if int(c) in COCO_TO_EX:
                        preds.append((COCO_TO_EX[int(c)], float(s), tuple(map(float, box))))
            dets.append(match_image(preds, gts))
            ngt.append(np.bincount([g[0] for g in gts], minlength=N_CLS).astype(float))
            if n % 100 == 0:
                print(f"[{mode}] {n}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)
        data[mode] = {"dets": dets, "n_gt": np.array(ngt)}
        with open(cache, "wb") as f:
            pickle.dump(data, f)                    # حفظ بعد كل وضع
    return data


def flatten(m):
    parts = [np.column_stack([d, np.full(len(d), i)]) for i, d in enumerate(m["dets"]) if len(d)]
    A = np.concatenate(parts) if parts else np.zeros((0, 4))
    idx_by_c = [np.where(A[:, 0] == c)[0] for c in range(N_CLS)]
    return {"A": A, "idx": idx_by_c, "n_gt": m["n_gt"]}


def ap_weighted(scores, tp, w, n_gt):
    if n_gt <= 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    ctp, cfp = np.cumsum((tp * w)[o]), np.cumsum(((1 - tp) * w)[o])
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def map_weighted(F, counts):
    aps = []
    for c in range(N_CLS):
        ix = F["idx"][c]
        a = F["A"][ix]
        aps.append(ap_weighted(a[:, 1], a[:, 2], counts[a[:, 3].astype(int)], float((counts * F["n_gt"][:, c]).sum())))
    return float(np.nanmean(aps)), aps


def main():
    import yaml
    from src.evaluator import load_split_rows
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_tuned.yaml")
    ap.add_argument("--cache", default="experiments/test_predictions.pkl")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default="experiments/bootstrap_results.csv")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rows = load_split_rows(Path("data/splits/test.csv"))
    cache = Path(a.cache); cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        data = pickle.load(open(cache, "rb")); print("loaded cache:", cache)
    else:
        data = run_inference(cfg, rows, cache)
    N = len(data["ids"]); strata = np.array(data["strata"])
    F = {m: flatten(data[m]) for m in MODES}
    pools = {"all": np.arange(N)}
    for s in ("low", "medium", "high"):
        if (strata == s).sum() >= 30:
            pools[s] = np.where(strata == s)[0]
    pairs = [(m, "raw") for m in MODES if m != "raw"] + [("adaptive", "fixed_gamma"), ("adaptive", "fixed_clahe")]
    rng = np.random.RandomState(int(cfg["project"]["seed"]))
    out = []
    for g, pool in pools.items():
        base = np.zeros(N); base[pool] = 1.0
        point = {m: map_weighted(F[m], base)[0] for m in MODES}
        boot = {m: np.empty(a.B) for m in MODES}
        for b in range(a.B):
            cnt = np.bincount(rng.choice(pool, len(pool)), minlength=N).astype(float)   # نفس السحب لكل الأوضاع
            for m in MODES:
                boot[m][b] = map_weighted(F[m], cnt)[0]
        for m in MODES:
            lo, hi = np.nanpercentile(boot[m], [2.5, 97.5])
            out.append({"group": g, "n_images": len(pool), "comparison": m, "mAP50": round(point[m], 4),
                        "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        for m, ref in pairs:
            d = boot[m] - boot[ref]; lo, hi = np.nanpercentile(d, [2.5, 97.5])
            out.append({"group": g, "n_images": len(pool), "comparison": f"{m} - {ref}",
                        "mAP50": round(point[m] - point[ref], 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                        "CI_excludes_0": bool(lo > 0 or hi < 0)})
        print(f"group {g} done", flush=True)
    keys = ["group", "n_images", "comparison", "mAP50", "ci_lo", "ci_hi", "CI_excludes_0"]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    for r in out:
        if r["group"] == "all":
            print(f"{r['comparison']:28s} {r['mAP50']:.4f}  95% CI [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  {r.get('CI_excludes_0', '')}")
    print("saved:", a.out)


if __name__ == "__main__":
    main()