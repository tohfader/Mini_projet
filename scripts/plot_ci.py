"""رسم mAP مع نطاقات الثقة من experiments/bootstrap_results.csv -> report/figures/map_ci.pdf"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open("experiments/bootstrap_results.csv", encoding="utf-8")))
modes = ["raw", "fixed_clahe", "fixed_gamma", "adaptive"]
groups = [g for g in ("all", "low", "medium") if any(r["group"] == g for r in rows)]
fig, ax = plt.subplots(figsize=(7, 3.4)); w = 0.2
for k, m in enumerate(modes):
    v, lo, hi = [], [], []
    for g in groups:
        r = next(x for x in rows if x["group"] == g and x["comparison"] == m)
        v.append(float(r["mAP50"])); lo.append(float(r["mAP50"]) - float(r["ci_lo"])); hi.append(float(r["ci_hi"]) - float(r["mAP50"]))
    ax.bar(np.arange(len(groups)) + k * w, v, w, yerr=[lo, hi], capsize=3, label=m)
ax.set_xticks(np.arange(len(groups)) + 1.5 * w); ax.set_xticklabels(groups)
ax.set_ylim(0.4, 0.65); ax.set_ylabel("mAP@0.5 (test)"); ax.legend(ncol=4, fontsize=8, loc="upper center")
fig.tight_layout(); Path("report/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("report/figures/map_ci.pdf"); print("saved report/figures/map_ci.pdf")
