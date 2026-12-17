"""
Traffic-Sign inference service (UNIFIED model: YOLO + Transformer + LSTM as one).

Endpoints:
  GET  /health
  POST /infer        -> single image: YOLO detections + annotated image
  POST /infer_batch  -> multiple images (best frames of one second): batched
                        detections + per-frame annotated images.

The model server loads UnifiedTrafficSignModel (yolo_tl_model.unified_model),
which owns the YOLO backbone, TransformerBlock and TemporalLSTM as a single
trainable nn.Module. For inference we use its fast YOLO.predict path.
"""
import base64
import os
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # allow `yolo_tl_model` import regardless of cwd

from yolo_tl_model.unified_model import UnifiedTrafficSignModel, DET_CLASSES
IMG_DET_SIZE = 640          # single best scale (small/far signs -> 640)
DEF_CONF = 0.25             # single best confidence threshold

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InferenceEngine:
    def __init__(self):
        self.model = None
        self.ready = False
        self.weight_path = None

    def load(self):
        self.model = UnifiedTrafficSignModel(
            weights_path=None,          # auto-pick highest-numbered runs/*/weights/best.pt
            num_classes=len(DET_CLASSES),
            device=device,
            img_size=IMG_DET_SIZE,
        )
        self.model.eval()
        self.ready = True
        print(f"[infer] unified model loaded on {device} "
              f"from {getattr(self.model, 'weights_path', '?')} "
              f"(imgsz={IMG_DET_SIZE}, conf={DEF_CONF})")

    @torch.no_grad()
    def _annotate(self, img_bgr, dets):
        out = img_bgr.copy()
        H, W = img_bgr.shape[:2]
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            name = d["class_name"]
            conf = d["confidence"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(
                out, f"{name} {conf:.2f}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA,
            )
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("could not encode annotated image")
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    def _detections_from_result(self, res, img_shape, conf_th):
        H, W = img_shape[:2]
        dets = []
        if res is None or res.boxes is None:
            return dets
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            cls_id = int(b.cls)
            conf = round(float(b.conf), 3)
            if conf < conf_th:
                continue
            name = DET_CLASSES[cls_id] if 0 <= cls_id < len(DET_CLASSES) else str(cls_id)
            dets.append({
                "class_name": name,
                "confidence": conf,
                "box": [x1, y1, x2, y2],
            })
        return dets

    def infer(self, img_bgr, conf_th=DEF_CONF, imgsz=IMG_DET_SIZE):
        res = self.model.predict(img_bgr, conf=conf_th, imgsz=int(imgsz))[0]
        dets = self._detections_from_result(res, img_bgr.shape, conf_th)
        annotated = self._annotate(img_bgr, dets)
        return {
            "width": img_bgr.shape[1],
            "height": img_bgr.shape[0],
            "detections": dets,
            "annotated": annotated,
        }

    def infer_batch(self, imgs_bgr, conf_th=DEF_CONF, imgsz=IMG_DET_SIZE):
        """Run one batched YOLO forward over a list of BGR frames."""
        results = self.model.yolo.predict(
            source=imgs_bgr, conf=conf_th, imgsz=int(imgsz), verbose=False
        )
        out = []
        for img, res in zip(imgs_bgr, results):
            dets = self._detections_from_result(res, img.shape, conf_th)
            annotated = self._annotate(img, dets)
            out.append({
                "width": img.shape[1],
                "height": img.shape[0],
                "detections": dets,
                "annotated": annotated,
            })
        return out


engine = InferenceEngine()
app = FastAPI(title="Traffic Sign Recognition API (unified)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ready": engine.ready, "device": str(device),
            "imgsz": IMG_DET_SIZE, "conf": DEF_CONF}


@app.on_event("startup")
def startup():
    try:
        engine.load()
    except Exception as e:
        print("WARNING - could not load unified model:", e)


@app.post("/infer")
async def infer(
    image: UploadFile = File(...),
    conf: float = DEF_CONF,
    imgsz: int = IMG_DET_SIZE,
):
    imgsz = int(min(1600, max(256, imgsz)))          # keep a sane range
    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image (jpg/png expected)")
    try:
        result = engine.infer(img, conf_th=conf, imgsz=imgsz)
    except Exception as e:
        raise HTTPException(500, f"inference failed: {e}") from e
    return result


@app.post("/infer_batch")
async def infer_batch(
    images: List[UploadFile] = File(...),
    conf: float = DEF_CONF,
    imgsz: int = IMG_DET_SIZE,
):
    """Batched inference for the best frames of a single second."""
    if not images:
        raise HTTPException(400, "no images provided")
    imgs = []
    for f in images:
        data = await f.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, f"could not decode image {f.filename}")
        imgs.append(img)
    try:
        results = engine.infer_batch(imgs, conf_th=conf, imgsz=imgsz)
    except Exception as e:
        raise HTTPException(500, f"batch inference failed: {e}") from e
    return {"count": len(results), "frames": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
