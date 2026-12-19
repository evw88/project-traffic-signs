# Traffic Sign Recognition (v4: YOLO11s + ResNet18 + ByteTrack + best-frame landmark)

A two-stage pipeline — a **YOLO11s detector** plus a **ResNet18 GTSRB classifier**
whose confident opinion can out-vote the detector — plus a web UI for image and
dashcam-video inference with **ByteTrack** tracking and **model-picked
best-frame landmark** selection.

## Project layout

```
.
├── server/
│   └── infer_api.py          # FastAPI service: /infer, /infer_second, /infer_track, /infer_batch, /health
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
│   │       ├── infer_track/route.js    # proxies POST /infer_track (per-frame ByteTrack)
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
- `GET  /health`           — model paths + device + tracker
- `POST /infer`            — single image → detections (+ detector/CNN opinions) + annotated image
- `POST /infer_second`     — one second of frames → **model-picked best-frame landmark** → detections on the winner
- `POST /infer_track`      — one frame → detections with **ByteTrack `track_id`s** (`reset=1` restarts the tracker)
- `POST /infer_batch`      — several images → batched detections (compat)

## Best-frame landmark (model-picked)

Dashcam footage wastes most frames on blur, haze or motion smear. Instead of
analysing every frame, the UI buffers ~9 frames per second and sends the whole
second to `POST /infer_second`, which runs the **detector on every frame** and
scores each frame by its **total detection confidence**:

- **`source: "model"`** (normal path) — the frame the pretrained model is most
  confident about wins; its detections become the landmark result. Frames with
  no detections score 0.
- **`source: "heuristic"`** (fallback, only when *no* frame in the second has
  a single detection) — a sharpness/contrast/motion heuristic picks a frame
  instead, so the second is still inspected rather than silently dropped.

`top=N` returns the N best frames instead. In live video the UI shows a badge
with the model-picked frame index and its quality score, once per second.

### Live video: ByteTrack + Kalman smoothing

In live mode every played frame is POSTed to `/infer_track`
(`?reset=1` on the first tracked frame). The server runs
`detector.track(persist=True, tracker="bytetrack.yaml")`, so each sign keeps a
stable `track_id` across frames. Because detection runs at ~9 Hz while the
video plays at 60 fps, the client extrapolates boxes between detections with
per-corner EMA velocity + exponential decay in a 60 fps `renderLoop`, fading
out boxes not re-confirmed for 0.6 s and dropping them after 1.2 s — rectangles
therefore refresh every frame instead of once per request. Frames arriving
while a request is in flight are dropped (not queued) to keep latency low.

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

Video mode tracks signs continuously: every frame is detected server-side with
ByteTrack (stable ids), the 60 fps client loop extrapolates the rectangles
between detections so they follow the video smoothly, and each second's
**model-picked best-frame landmark** (highest total detection confidence,
heuristic only when nothing was detected) gets the badge and a full detection
pass. A confidence slider and a sign-scale (imgsz) selector are exposed:
small/far signs need a higher imgsz (960/1280) and a lower confidence.
