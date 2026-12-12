"""Attach ExDark ground truth to the existing split CSVs (does NOT change the splits).
Class ids follow ExDark order (Bicycle=0 ... Table=11)."""
import csv, shutil
from collections import Counter
from pathlib import Path

CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
           "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
CID = {c.lower(): i for i, c in enumerate(CLASSES)}
ANNO_ROOT = Path("data/raw/ExDark_Anno")
LABEL_ROOT = Path("data/labels")
SPLIT_DIR = Path("data/splits")

index = {}
for p in ANNO_ROOT.rglob("*.txt"):
    if p.name.startswith("._"):
        continue
    index.setdefault(Path(p.name[:-4]).stem.lower(), p)   # 2015_03290.jpg.txt -> 2015_03290
print("annotation files indexed:", len(index))

stats = Counter(); per_class = Counter()
for csv_path in sorted(SPLIT_DIR.glob("*.csv")):
    with csv_path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f); fields = rd.fieldnames; rows = list(rd)
    shutil.copy(csv_path, csv_path.with_suffix(".csv.bak"))
    for r in rows:
        img = Path(r["image_path"]); src = index.get(img.stem.lower())
        r["annotation_path"] = ""; r["box_count"] = "0"
        stats[f"{csv_path.stem}_images"] += 1
        if src is None:
            stats[f"{csv_path.stem}_no_annotation"] += 1
            continue
        W, H = float(r["width"]), float(r["height"])
        lines = []
        for ln in src.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = ln.split()
            if not t or t[0].startswith("%") or t[0].lower() not in CID:
                continue
            l, tp, w, h = map(float, t[1:5])
            x1, y1 = max(0.0, l), max(0.0, tp)
            x2, y2 = min(W, l + w), min(H, tp + h)
            if x2 <= x1 or y2 <= y1:
                continue
            k = CID[t[0].lower()]; per_class[CLASSES[k]] += 1
            lines.append(f"{k} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        if lines:
            out = LABEL_ROOT / r["category"] / f"{img.stem}.txt"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            r["annotation_path"] = out.as_posix(); r["box_count"] = str(len(lines))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    n = stats[f"{csv_path.stem}_images"]; miss = stats[f"{csv_path.stem}_no_annotation"]
    print(f"{csv_path.name}: {n} images, {n-miss} with boxes, {sum(int(x['box_count']) for x in rows)} boxes")
print("boxes per class:", dict(per_class))