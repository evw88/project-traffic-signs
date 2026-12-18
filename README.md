# Traffic Sign Recognition (v4: YOLO11s + ResNet18 + best-frame landmark)

A two-stage pipeline — a **YOLO11s detector** plus a **ResNet18 GTSRB classifier**
whose confident opinion can out-vote the detector — plus a web UI for image and
dashcam-video inference with **best-frame landmark** selection.

## Project layout

```
.
├── server/
│   └── infer_api.py          # FastAPI service: /infer, /infer_second, /infer_batch, /health
├── yolo_tl_model/
│   ├── __init__.py           # package exports
│   ├── modules.py            # TransformerBlock, TemporalLSTM (legacy unified model)
│   └── unified_model.py      # UnifiedTrafficSignModel (YOLO + Transformer + LSTM)
├── ui/
│   ├── app/
│   │   ├── page.js           # React UI (photo + dashcam live with best-frame landmark)
│   │   ├── layout.js
│   │   ├── globals.css
│   │   └── api/
│   │       ├── infer/route.js          # proxies POST /infer (single image)
│   │       ├── infer_second/route.js   # proxies POST /infer_second (one second → landmark)
│   │       └── infer_batch/route.js    # proxies POST /infer_batch (several frames)
│   ├── next.config.mjs
│   ├── package.json
│   └── package-lock.json
├── train_v4.ipynb            # trains the v4 detector + classifier + temporal head
├── train_unified.py          # legacy unified training: images + unlabeled video
├── requirements.txt          # python dependencies
├── database/
│   └── car/                  # labeled YOLO dataset (train/valid/test, 15 classes)
├── runs_v2/det_clean/        # v4 detector weights (YOLO11s best.pt)
├── outputs_v2/               # v4 classifier (resnet18_gtsrb.pth) + temporal.pth
├── runs/                     # legacy detector weights
├── .gitignore
└── README.md
```

## Run

```bash
# 1. Install Python deps
pip install -r requirements.txt

# 2. Start the API server (port 8001) — loads the v4 models
python server/infer_api.py

# 3. Start the UI (port 3000)
cd ui && npm install && npm run dev
```

Endpoints:
- `GET  /health`           — model paths + device
- `POST /infer`            — single image → detections (+ detector/CNN opinions) + annotated image
- `POST /infer_second`     — one second of frames → **best-frame landmark** → detections on the winner
- `POST /infer_batch`      — several images → batched detections (compat)

## Best-frame landmark

Dashcam footage wastes most frames on blur, haze or motion smear. Instead of
analysing every frame, the UI buffers ~9 frames per second and sends the whole
second to `POST /infer_second`, which scores each frame on:

| measure   | what it catches                          | weight |
|-----------|------------------------------------------|--------|
| sharpness | blur (log Laplacian variance)            | 0.6    |
| contrast  | haze / flat lighting (grayscale std)     | 0.2    |
| motion    | a sign just entered the view             | 0.2    |

Scores are min-max normalised across the second, and only the **best frame (the
landmark)** is run through the detector — fewer requests, no blurry frames,
better detections. `top=N` returns the N best frames instead.

## Training (v4)

Run `train_v4.ipynb` end-to-end. It:

1. trains the YOLO11s detector on the leakage-checked dataset → `runs_v2/det_clean/weights/best.pt`
2. trains a ResNet18 GTSRB classifier at 96×96 → `outputs_v2/resnet18_gtsrb.pth`
3. trains the temporal head → `outputs_v2/temporal.pth`

At inference the detector votes its class with its confidence; a confident CNN
opinion (conf > 0.9) on a non-light class adds `0.5 × conf` for its class and
the winner becomes the displayed label.

Legacy unified training (YOLO + Transformer + LSTM as one model) still works:
```bash
python train_unified.py --epochs 10 --seq_len 4 --imgsz 320 --batch 4 --device cpu --save unified.pt
```

## Video recognition

Video mode buffers ~9 frames per second while the file plays, picks the
best-frame landmark of each second (sharpness + contrast + motion), detects on
it once per second, and draws boxes aligned to the video frame. A confidence
slider and a sign-scale (imgsz) selector are exposed: small/far signs need a
higher imgsz (960/1280) and a lower confidence.
