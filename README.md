# Traffic Sign Recognition (Unified YOLO + Transformer + LSTM)

A single end-to-end model that trains **YOLO backbone + Transformer + LSTM as one**
with a single optimizer, plus a web UI for image and dashcam-video inference.

## Project layout

```
.
├── server/
│   └── infer_api.py          # FastAPI service: /infer, /infer_batch, /health
├── yolo_tl_model/
│   ├── __init__.py           # package exports
│   ├── modules.py            # TransformerBlock, TemporalLSTM
│   └── unified_model.py      # UnifiedTrafficSignModel (YOLO + Transformer + LSTM, one nn.Module)
├── ui/
│   ├── app/
│   │   ├── page.js           # React UI (no user-exposed parameters; best-frames-per-second video)
│   │   ├── layout.js
│   │   ├── globals.css
│   │   └── api/
│   │       ├── infer/route.js        # proxies POST /infer (single image)
│   │       └── infer_batch/route.js  # proxies POST /infer_batch (video best frames)
│   ├── next.config.mjs
│   ├── package.json
│   └── package-lock.json
├── train_unified.py          # unified training: labeled images + unlabeled video together
├── requirements.txt          # python dependencies
├── database/
│   ├── car/                  # labeled YOLO dataset (train/valid/test, 15 classes)
│   └── video.mp4             # unlabeled dashcam video for self-supervised training
├── runs/                     # trained weights (best.pt) auto-detected on server start
├── weights/                  # additional weight files
├── yolov8n.pt                # base YOLOv8n weights
├── .gitignore
└── README.md
```

## Run

```bash
# 1. Install Python deps
pip install -r requirements.txt

# 2. Start the API server (port 8001)
python server/infer_api.py

# 3. Start the UI (port 3000)
cd ui && npm install && npm run dev
```

Endpoints:
- `GET  /health`
- `POST /infer`        — single image → detections + annotated image
- `POST /infer_batch`  — several frames (best frames of one second) → batched detections

## Training (unified: YOLO + Transformer + LSTM, one model)

Train on labeled pictures only:
```bash
python train_unified.py --epochs 10 --seq_len 4 --imgsz 320 --batch 4 --device cpu --save unified.pt
```

Train on labeled pictures **and unlabeled video** at the same time (recommended):
```bash
python train_unified.py --epochs 10 --seq_len 4 --imgsz 320 --batch 4 \
    --video database/video.mp4 --device cpu --save unified.pt
```

The unified model auto-loads the most recent `runs/**/weights/best.pt` (or `yolov8n.pt`) on server start.

## Video recognition

Video mode grabs frames while the file plays, scores them (contrast + motion), keeps only
the best 5 frames of each second, and sends them as one batched request — far fewer requests
and no per-frame lag. Boxes are drawn aligned to the video frame (no wrong-frame placement).
There are no user-exposed confidence/scale sliders; a single best setup (conf 0.25, imgsz 640)
is used.
