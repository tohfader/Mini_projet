from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from src.enhance import enhance_image
from src.evaluator import load_split_rows


def draw_detections(bgr_img: np.ndarray, result, class_names: dict) -> np.ndarray:
    canvas = bgr_img.copy()
    if result is None or result.boxes is None:
        return canvas

    xyxy = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for box, cls_v, conf_v in zip(xyxy, cls_ids, confs):
        x1, y1, x2, y2 = map(int, box)
        cls_int = int(cls_v)
        label_name = class_names.get(cls_int, str(cls_int))
        caption = f"{label_name} {conf_v:.2f}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        text_y = max(18, y1 - 6)
        cv2.putText(
            canvas,
            caption,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 120),
            2,
            cv2.LINE_AA,
        )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Save side-by-side qualitative examples.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-samples", type=int, default=6)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split_csv = Path(cfg["paths"]["splits_dir"]) / f"{args.split}.csv"
    rows = load_split_rows(split_csv)

    # إعطاء أولوية للصور منخفضة الإضاءة (low) لإظهار أثر التحسين بوضوح
    low_rows = [r for r in rows if r.get("illumination_stratum") == "low"]
    other_rows = [r for r in rows if r.get("illumination_stratum") != "low"]
    selected_rows: List[dict] = (low_rows + other_rows)[: max(1, args.num_samples)]

    model = YOLO(cfg["detector"]["model_name"])
    class_names = model.names if isinstance(model.names, dict) else {}

    conf_th = float(cfg["detector"]["conf_threshold"])
    iou_th = float(cfg["detector"]["iou_threshold"])
    imgsz = int(cfg["detector"]["imgsz"])
    device = str(cfg["detector"]["device"])

    out_dir = Path(cfg["paths"]["experiments_dir"]) / "figures" / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    for idx, row in enumerate(selected_rows, start=1):
        img_path = Path(row["image_path"])
        raw_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue

        enh_bgr = enhance_image(raw_bgr, mode="adaptive", cfg=cfg)

        raw_res = model.predict(
            source=raw_bgr, conf=conf_th, iou=iou_th, imgsz=imgsz, device=device, verbose=False
        )[0]
        enh_res = model.predict(
            source=enh_bgr, conf=conf_th, iou=iou_th, imgsz=imgsz, device=device, verbose=False
        )[0]

        raw_vis = draw_detections(raw_bgr, raw_res, class_names)
        enh_vis = draw_detections(enh_bgr, enh_res, class_names)

        # توحيد الارتفاع للدمج الأفقي
        target_h = 480
        raw_resized = cv2.resize(
            raw_vis, (int(raw_vis.shape[1] * target_h / raw_vis.shape[0]), target_h)
        )
        enh_resized = cv2.resize(
            enh_vis, (int(enh_vis.shape[1] * target_h / enh_vis.shape[0]), target_h)
        )

        cv2.putText(
            raw_resized, "RAW", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2
        )
        cv2.putText(
            enh_resized, "ADAPTIVE", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2
        )

        panel = np.hstack([raw_resized, enh_resized])
        sample_id = row.get("sample_id", f"sample_{idx:02d}")
        stratum = row.get("illumination_stratum", "unknown")
        out_file = out_dir / f"{idx:02d}_{sample_id}_{stratum}.png"
        cv2.imwrite(str(out_file), panel)
        saved_count += 1

    print(f"تم حفظ {saved_count} صورة مقارنة في: {out_dir}")


if __name__ == "__main__":
    main()