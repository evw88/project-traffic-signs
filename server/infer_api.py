"""
Traffic-Sign inference service (v4: YOLO11s detector + ResNet18 GTSRB opinion).

Endpoints:
  GET  /health
  POST /infer         -> single image: detections + CNN opinion + annotated image
  POST /infer_second  -> one second of video frames: BEST-FRAME LANDMARK
                         selection, then detections on the landmark frame(s)
  POST /infer_batch   -> several images: batched detections (compat)

Models trained by train_v4.ipynb:
  detector    runs_v2/det_clean/weights/best.pt   YOLO11s, 15 classes, imgsz 640
  classifier  outputs_v2/resnet18_gtsrb.pth       ResNet18, 43 GTSRB classes, 96x96

Run AFTER train_v4.ipynb finished:   python server/infer_api.py     (port 8001)
"""
import base64
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DET_WEIGHTS = ROOT / "runs_v2" / "det_clean" / "weights" / "best.pt"
CLF_WEIGHTS = ROOT / "outputs_v2" / "resnet18_gtsrb.pth"
IMG_DET_SIZE = 640          # the v4 detector was trained at 640
DEF_CONF = 0.25             # notebook's operating point

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DET_CLASSES = ["Green Light", "Red Light", "Speed Limit 10", "Speed Limit 100",
               "Speed Limit 110", "Speed Limit 120", "Speed Limit 20", "Speed Limit 30",
               "Speed Limit 40", "Speed Limit 50", "Speed Limit 60", "Speed Limit 70",
               "Speed Limit 80", "Speed Limit 90", "Stop"]

# GTSRB class id -> detector class name (shared classes only), from train_v4.ipynb
SHARED = {0: "Speed Limit 20", 1: "Speed Limit 30", 2: "Speed Limit 50",
          3: "Speed Limit 60", 4: "Speed Limit 70", 5: "Speed Limit 80",
          7: "Speed Limit 100", 8: "Speed Limit 120", 14: "Stop"}

# same preprocessing the ResNet18 was trained with (train_v4.ipynb)
EVAL_TF = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


# --------------------------------------------------------------------------- #
#  BEST-FRAME LANDMARK: pick the best frame(s) of one second                   #
# --------------------------------------------------------------------------- #
def best_frame_landmark(frames, top=1):
    """Pick the best frame(s) of one second — the *landmark* frames.

    Each frame is scored on three measures, min-max normalised across the
    second so they are comparable:

      sharpness  log(1 + Laplacian variance)   — blur destroys detections
      contrast   grayscale std                 — flat/hazy frames are hard
      motion     |frame - previous frame| mean — new content (a sign just
                                                 entered the view)

    score = 0.6 * sharpness + 0.2 * contrast + 0.2 * motion

    frames : list of BGR ndarrays, one second, in capture order.
    returns : [(index, score)] sorted best-first, at most `top` entries.
    """
    if not frames:
        return []
    sharp, contrast, motion, prev = [], [], [], None
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        contrast.append(float(g.std()))
        motion.append(0.0 if prev is None
                      else float(np.abs(g.astype(np.int16) - prev).mean()))
        prev = g.astype(np.int16)

    def norm(xs):
        lo, hi = min(xs), max(xs)
        return [0.0] * len(xs) if hi - lo < 1e-9 else [(x - lo) / (hi - lo) for x in xs]

    ns = norm([float(np.log1p(x)) for x in sharp])
    nc = norm(contrast)
    nm = norm(motion)
    scores = [0.6 * a + 0.2 * b + 0.2 * c for a, b, c in zip(ns, nc, nm)]
    order = sorted(range(len(frames)), key=lambda i: scores[i], reverse=True)
    return [(i, round(scores[i], 4)) for i in order[:max(1, int(top))]]


class InferenceEngine:
    def __init__(self):
        self.detector = None
        self.clf = None
        self.ready = False

    def load(self):
        t0 = time.time()
        missing = [str(p) for p in (DET_WEIGHTS, CLF_WEIGHTS) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "missing v4 model file(s): " + ", ".join(missing)
                + " — run train_v4.ipynb first")

        # --- YOLO11s detector (15 traffic-sign classes) ---
        self.detector = YOLO(str(DET_WEIGHTS))

        # --- ResNet18 GTSRB classifier (43 classes) for per-crop opinions ---
        self.clf = models.resnet18(weights=None)
        self.clf.fc = nn.Linear(self.clf.fc.in_features, 43)
        self.clf.load_state_dict(torch.load(CLF_WEIGHTS, map_location=device))
        self.clf.to(device).eval()

        self.ready = True
        print(f"[infer] v4 models loaded in {time.time() - t0:.1f}s on {device} | "
              f"detector={DET_WEIGHTS.relative_to(ROOT)} | "
              f"classifier={CLF_WEIGHTS.relative_to(ROOT)} "
              f"(imgsz={IMG_DET_SIZE}, conf={DEF_CONF})")

    # ------------------------------------------------------------- CNN opinion
    @torch.no_grad()
    def cnn_opinion(self, img_bgr, box):
        """ResNet18's opinion on one detected crop -> (shared class name|None, conf)."""
        x1, y1, x2, y2 = box
        crop = img_bgr[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0:
            return None, 0.0
        x = EVAL_TF(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        x = x.unsqueeze(0).to(device)
        conf, idx = self.clf(x).softmax(1)[0].max(0)
        return SHARED.get(int(idx)), float(conf)

    @staticmethod
    def fuse(detector_class, det_conf, cnn_class, cnn_conf):
        """Voting rule from train_v4.ipynb: the detector votes its class with
        det_conf; a confident CNN opinion (conf > 0.9) on a non-light class
        adds 0.5 * conf for its class; the winner becomes class_name."""
        votes = {detector_class: det_conf}
        if cnn_class and cnn_conf > 0.9 and "Light" not in detector_class:
            votes[cnn_class] = votes.get(cnn_class, 0.0) + 0.5 * cnn_conf
        return max(votes, key=votes.get)

    # ------------------------------------------------------------- detections
    def _detections(self, img, res, conf_th, annotate=True):
        H, W = img.shape[:2]
        out = img.copy()
        detections = []
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            try:
                tid = int(b.id) if b.id is not None else None   # ByteTrack id
            except Exception:
                tid = None
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            cls_id = int(b.cls)
            det_name = DET_CLASSES[cls_id] if 0 <= cls_id < len(DET_CLASSES) else str(cls_id)
            det_conf = float(b.conf)

            # CNN opinion (lights excluded — their colour changes, no voting)
            cnn_name, cnn_conf = "", 0.0
            if "Light" not in det_name:
                cnn_name, cnn_conf = self.cnn_opinion(img, (x1, y1, x2, y2))
                cnn_name = cnn_name or ""

            final = self.fuse(det_name, det_conf, cnn_name or None, cnn_conf)
            detections.append({
                "class_name": final,
                "confidence": round(det_conf, 3),
                "detector_class": det_name,
                "cnn_class": cnn_name,
                "cnn_conf": round(cnn_conf, 3),
                "track_id": tid,
                "box": [x1, y1, x2, y2],
            })

            if not annotate:
                continue
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(out, f"{final} {det_conf:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
            if cnn_name and cnn_name != final:
                cv2.putText(out, f"{cnn_name} {cnn_conf:.2f}", (x1, min(H - 5, y2 + 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 80), 1, cv2.LINE_AA)

        if not annotate:
            return {"width": W, "height": H, "detections": detections}
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("could not encode annotated image")
        annotated = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        return {"width": W, "height": H, "detections": detections, "annotated": annotated}

    # ------------------------------------------------------------------ infer
    def infer(self, img, conf_th=DEF_CONF, imgsz=IMG_DET_SIZE):
        res = self.detector.predict(source=img, conf=conf_th, imgsz=int(imgsz),
                                    verbose=False)[0]
        return self._detections(img, res, conf_th)

    def infer_batch(self, imgs, conf_th=DEF_CONF, imgsz=IMG_DET_SIZE):
        results = self.detector.predict(source=list(imgs), conf=conf_th,
                                        imgsz=int(imgsz), verbose=False)
        return [self._detections(img, res, conf_th)
                for img, res in zip(imgs, results)]

    def infer_second(self, imgs, conf_th=DEF_CONF, imgsz=IMG_DET_SIZE, top=1):
        """Best-frame landmark over one second, then detection on the winners.

        Landmark selection is done by the PRETRAINED MODEL itself: every frame
        of the second is run through the YOLO11s detector and scored by its
        total detection confidence — the frame where the model sees the most
        confident signs is the landmark. Only if no frame yields any detection
        (no landmark exists) does it fall back to the classic heuristic
        (sharpness + contrast + motion).
        """
        if not imgs:
            return {"count": 0, "selected": 0, "source": "none",
                    "landmarks": [], "results": []}

        # --- pass 1: the detector votes on every frame of the second ---
        results = self.detector.predict(source=list(imgs), conf=conf_th,
                                        imgsz=int(imgsz), verbose=False)
        model_scores = [round(sum(float(b.conf) for b in r.boxes), 4)
                        for r in results]

        if max(model_scores) > 0:
            # a landmark exists -> the pretrained model picks it
            order = sorted(range(len(imgs)), key=lambda i: model_scores[i],
                           reverse=True)
            marks = [(i, model_scores[i]) for i in order[:max(1, int(top))]]
            source = "model"
        else:
            # no sign anywhere in the second -> heuristic fallback
            marks = best_frame_landmark(imgs, top=top)
            source = "heuristic"

        out = []
        for idx, score in marks:
            r = self._detections(imgs[idx], results[idx], conf_th)
            r["landmark_index"] = idx
            r["landmark_score"] = score
            out.append(r)
        return {
            "count": len(imgs),
            "selected": len(marks),
            "source": source,
            "landmarks": [{"index": i, "score": s} for i, s in marks],
            "results": out,
        }

    # ------------------------------------------------------- live ByteTrack
    def track_frame(self, img, conf_th=DEF_CONF, imgsz=IMG_DET_SIZE,
                    reset=False):
        """One live frame through YOLO + ByteTrack (Kalman-predicted boxes).

        The tracker persists between calls, so boxes keep stable ids across
        frames and the Kalman filter predicts position between detections.
        `reset=True` starts a fresh tracking session (new video).
        """
        if reset:
            pred = getattr(self.detector, "predictor", None)
            for t in (getattr(pred, "trackers", None) or []):
                t.reset()
        res = self.detector.track(source=img, conf=conf_th, imgsz=int(imgsz),
                                  persist=True, tracker="bytetrack.yaml",
                                  verbose=False)[0]
        return self._detections(img, res, conf_th, annotate=False)


engine = InferenceEngine()

app = FastAPI(title="Traffic Sign Recognition API (v4)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


@app.get("/health")
def health():
    return {"ready": engine.ready, "device": str(device),
            "detector": str(DET_WEIGHTS.relative_to(ROOT)) if DET_WEIGHTS.exists() else None,
            "classifier": str(CLF_WEIGHTS.relative_to(ROOT)) if CLF_WEIGHTS.exists() else None,
            "tracker": "bytetrack", "imgsz": IMG_DET_SIZE, "conf": DEF_CONF}


async def _decode_all(images: List[UploadFile]):
    imgs = []
    for f in images:
        data = await f.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, f"could not decode image {f.filename}")
        imgs.append(img)
    return imgs


@app.post("/infer")
async def infer(image: UploadFile = File(...), conf: float = DEF_CONF,
                imgsz: int = IMG_DET_SIZE):
    imgsz = int(min(1600, max(256, imgsz)))          # keep a sane range
    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image (jpg/png expected)")
    try:
        return engine.infer(img, conf_th=conf, imgsz=imgsz)
    except Exception as e:
        raise HTTPException(500, f"inference failed: {e}") from e


@app.post("/infer_track")
async def infer_track(image: UploadFile = File(...), conf: float = DEF_CONF,
                      imgsz: int = IMG_DET_SIZE, reset: int = 0):
    """One live video frame -> YOLO + ByteTrack (Kalman-predicted boxes).

    Tracker state persists between calls, so track ids stay stable while the
    video plays. Pass reset=1 on the first frame of a new video.
    """
    imgsz = int(min(1600, max(256, imgsz)))
    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image (jpg/png expected)")
    try:
        return engine.track_frame(img, conf_th=conf, imgsz=imgsz,
                                  reset=bool(reset))
    except Exception as e:
        raise HTTPException(500, f"tracking failed: {e}") from e


@app.post("/infer_second")
async def infer_second(images: List[UploadFile] = File(...),
                       conf: float = DEF_CONF, imgsz: int = IMG_DET_SIZE,
                       top: int = 1):
    """One second of frames -> best-frame landmark -> detections on winner(s).

    The landmark is chosen by the pretrained detector itself (highest total
    detection confidence); falls back to the sharpness/contrast heuristic
    only when no frame contains a sign.
    """
    if not images:
        raise HTTPException(400, "no images provided")
    imgsz = int(min(1600, max(256, imgsz)))
    top = int(min(5, max(1, top)))
    try:
        imgs = await _decode_all(images)
        return engine.infer_second(imgs, conf_th=conf, imgsz=imgsz, top=top)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"landmark inference failed: {e}") from e


@app.post("/infer_batch")
async def infer_batch(images: List[UploadFile] = File(...),
                      conf: float = DEF_CONF, imgsz: int = IMG_DET_SIZE):
    """Batched inference over several images (compat endpoint)."""
    if not images:
        raise HTTPException(400, "no images provided")
    imgsz = int(min(1600, max(256, imgsz)))
    try:
        imgs = await _decode_all(images)
        return {"count": len(imgs), "frames": engine.infer_batch(imgs, conf_th=conf,
                                                                 imgsz=imgsz)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"batch inference failed: {e}") from e


@app.on_event("startup")
def startup():
    try:
        engine.load()
    except Exception as e:
        print("WARNING - could not load v4 models:", e)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
