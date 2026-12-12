
import argparse, copy, itertools, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from ultralytics import YOLO

from src.evaluator import evaluate_mode, load_split_rows, save_csv

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--config", default="configs/experiment_tuned.yaml")
ap.add_argument("--out", default="experiments/tuning_val_adaptive_v2.csv")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
rows = load_split_rows(Path("data/splits/val.csv"))
rows = random.Random(cfg["project"]["seed"]).sample(rows, min(args.n, len(rows)))
model = YOLO(cfg["detector"].get("model_name") or cfg["detector"].get("weights", "yolov8n.pt"))

results, scores = [], {}
for target, min_g, max_clip in itertools.product([50.0, 70.0, 90.0], [0.7, 0.8, 0.9], [1.0, 2.0]):
    c2 = copy.deepcopy(cfg)
    c2["proposed"].update(target_mean_luma=target, min_gamma=min_g, max_gamma=1.0,
                          min_clahe_clip=1.0, max_clahe_clip=max_clip)
    r = evaluate_mode(model, rows, "adaptive", c2, progress_every=0)
    tag = f"target={target},min_gamma={min_g},max_gamma=1.0,max_clip={max_clip}"
    r["tag"], r["split"] = tag, "val"
    results.append(r); save_csv(Path(args.out), results)
    scores[tag] = (float(r["mAP@0.5"]), c2["proposed"])
    print(f"{tag:60s} val mAP@0.5 = {r['mAP@0.5']}  (low={r['mAP_low']} med={r['mAP_medium']} high={r['mAP_high']})", flush=True)

best = max(scores, key=lambda k: scores[k][0])
cfg["proposed"] = scores[best][1]
yaml.safe_dump(cfg, open(args.config, "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
print("\nBEST adaptive v2 (val):", best, scores[best][0])
print("updated:", args.config)