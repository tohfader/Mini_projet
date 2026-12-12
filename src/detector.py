from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


class Detector:
    def __init__(self, cfg: dict, imgsz: int = 640) -> None:
        self.model = YOLO(cfg.get("weights", "yolov8n.pt"))
        self.conf = float(cfg.get("conf", 0.25))
        self.iou = float(cfg.get("iou", 0.50))
        self.device = str(cfg.get("device", "cpu"))
        self.imgsz = int(imgsz)

    def predict(self, img_bgr: np.ndarray, image_id: str) -> tuple[list[dict], float]:
        h, w = img_bgr.shape[:2]
        t0 = cv2.getTickCount()
        res = self.model.predict(
            source=img_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        dt_ms = ((cv2.getTickCount() - t0) / cv2.getTickFrequency()) * 1000.0

        preds = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            boxes = res[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for box, score, cls_id in zip(xyxy, confs, clss):
                preds.append({
                    "image_id": image_id,
                    "class_id": int(cls_id),
                    "score": float(score),
                    "bbox": [
                        float(np.clip(box[0], 0, w)),
                        float(np.clip(box[1], 0, h)),
                        float(np.clip(box[2], 0, w)),
                        float(np.clip(box[3], 0, h)),
                    ],
                })
        return preds, float(dt_ms)


def load_gts(label_path: Path, width: int, height: int, image_id: str) -> list[dict]:
    if not label_path.exists():
        return []
    gts = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy = float(parts[1]) * width, float(parts[2]) * height
        bw, bh = float(parts[3]) * width, float(parts[4]) * height
        gts.append({
            "image_id": image_id,
            "class_id": cls_id,
            "bbox": [
                max(0.0, cx - bw / 2.0),
                max(0.0, cy - bh / 2.0),
                min(float(width), cx + bw / 2.0),
                min(float(height), cy + bh / 2.0),
            ],
        })
    return gts