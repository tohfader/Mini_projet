
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from ultralytics import YOLO

from src.evaluator import evaluate_mode, load_split_rows, save_csv

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=0, help="0 = كل الصور")
ap.add_argument("--modes", nargs="+", default=["raw", "fixed_clahe", "fixed_gamma", "adaptive"])
ap.add_argument("--config", default="configs/experiment.yaml")
ap.add_argument("--out", default="")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
rows = load_split_rows(Path(f"data/splits/{args.split}.csv"))
if args.limit:
    rows = rows[: args.limit]            # أول N صورة (ثابتة وقابلة للتكرار)
model = YOLO(cfg["detector"].get("model_name") or cfg["detector"].get("weights", "yolov8n.pt"))
out = Path(args.out or f"experiments/quick_{args.split}{'_' + str(args.limit) if args.limit else ''}.csv")
results = []
for m in args.modes:
    print(f"== {m} ({len(rows)} images) ==", flush=True)
    r = evaluate_mode(model, rows, m, cfg)
    r["split"] = args.split
    results.append(r)
    save_csv(out, results)               # حفظ بعد كل وضع
    print({k: r[k] for k in ("mode", "mAP@0.5", "precision_at_0_5", "recall_at_0_5",
                             "false_positives", "latency_ms_per_image")}, flush=True)
print("saved:", out)