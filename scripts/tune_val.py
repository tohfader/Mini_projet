"""ضبط الوسائط على VALIDATION فقط (لا يلمس test).
    python scripts\tune_val.py --n 300
يكتب: experiments\tuning_val.csv  و  configs\experiment_tuned.yaml
ثم شغّل test بالإعدادات المجمّدة:
    python scripts\run_quick.py --config configs\experiment_tuned.yaml
"""
import argparse
import copy
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from ultralytics import YOLO

from src.evaluator import evaluate_mode, load_split_rows, save_csv

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300, help="عدد صور val المستعملة (عينة ثابتة seed)")
ap.add_argument("--config", default="configs/experiment.yaml")
ap.add_argument("--out", default="experiments/tuning_val.csv")
ap.add_argument("--tuned", default="configs/experiment_tuned.yaml")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
rows = load_split_rows(Path("data/splits/val.csv"))
rows = random.Random(cfg["project"]["seed"]).sample(rows, min(args.n, len(rows)))
model = YOLO(cfg["detector"].get("model_name") or cfg["detector"].get("weights", "yolov8n.pt"))

results, scores = [], {}


def run(family, tag, mode, c2):
    r = evaluate_mode(model, rows, mode, c2, progress_every=0)
    r["family"], r["tag"], r["split"] = family, tag, "val"
    results.append(r)
    save_csv(Path(args.out), results)
    s = float(r["mAP@0.5"])
    scores[(family, tag)] = (s, c2)
    print(f"{family:12s} {tag:40s} val mAP@0.5 = {s:.4f}", flush=True)


run("raw", "raw", "raw", cfg)

for g in [0.5, 0.6, 0.7, 0.8, 0.9]:
    c2 = copy.deepcopy(cfg); c2["baselines"]["gamma"]["gamma_value"] = g
    run("fixed_gamma", f"gamma={g}", "fixed_gamma", c2)

for clip in [1.0, 2.0, 3.0, 4.0]:
    c2 = copy.deepcopy(cfg); c2["baselines"]["clahe"]["clip_limit"] = clip
    run("fixed_clahe", f"clip={clip}", "fixed_clahe", c2)

for target, min_g, max_clip in itertools.product([50.0, 70.0, 90.0, 110.0], [0.5, 0.7], [1.0, 2.0, 3.0]):
    c2 = copy.deepcopy(cfg)
    c2["proposed"].update(target_mean_luma=target, min_gamma=min_g,
                          min_clahe_clip=1.0, max_clahe_clip=max_clip)
    run("adaptive", f"target={target},min_gamma={min_g},max_clip={max_clip}", "adaptive", c2)

best = {}
tuned = copy.deepcopy(cfg)
for fam in ("fixed_gamma", "fixed_clahe", "adaptive"):
    key = max((k for k in scores if k[0] == fam), key=lambda k: scores[k][0])
    best[fam] = {"setting": key[1], "val_mAP@0.5": scores[key][0]}
    c2 = scores[key][1]
    if fam == "fixed_gamma":
        tuned["baselines"]["gamma"] = c2["baselines"]["gamma"]
    elif fam == "fixed_clahe":
        tuned["baselines"]["clahe"] = c2["baselines"]["clahe"]
    else:
        tuned["proposed"] = c2["proposed"]
best["raw"] = {"val_mAP@0.5": scores[("raw", "raw")][0]}

Path(args.tuned).parent.mkdir(parents=True, exist_ok=True)
yaml.safe_dump(tuned, open(args.tuned, "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
print("\nBEST (على val):", json.dumps(best, ensure_ascii=False, indent=2))
print("saved:", args.out, "and", args.tuned)