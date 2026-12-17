"""
Unified traffic-sign recognition model: YOLO backbone + Transformer + LSTM
trained as ONE single model.

UnifiedTrafficSignModel is a single torch.nn.Module that owns:
  - the YOLOv8n backbone/neck/detect head (all parameters trainable),
  - a TransformerBlock applied to a captured neck feature map,
  - a TemporalLSTM over a sequence of per-frame features,
  - a class-refinement head.

A single AdamW optimizer over module.parameters() trains all three components
jointly (YOLO + Transformer + LSTM) instead of three separate models.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

from .modules import TemporalLSTM, TransformerBlock

DET_CLASSES = [
    "Green Light", "Red Light", "Speed Limit 10", "Speed Limit 100",
    "Speed Limit 110", "Speed Limit 120", "Speed Limit 20", "Speed Limit 30",
    "Speed Limit 40", "Speed Limit 50", "Speed Limit 60", "Speed Limit 70",
    "Speed Limit 80", "Speed Limit 90", "Stop",
]


def _select_best_weights() -> str:
    """Pick the trained detector to serve.

    Prefers the highest-numbered run (yolov8n_traffic_signs-7 over -6 ... base):
    the run number reflects training order/quality, while mtimes get rewritten
    by git checkouts. Falls back to most-recent best.pt, then yolov8n.pt.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    candidates = list(root.rglob("runs/**/weights/best.pt"))
    if not candidates:
        return "yolov8n.pt"

    def run_number(p: Path) -> int:
        run_name = p.parent.parent.name          # e.g. yolov8n_traffic_signs-7
        tail = run_name.rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else 0

    best = max(candidates, key=lambda p: (run_number(p), p.stat().st_mtime))
    return str(best.resolve())


class UnifiedTrafficSignModel(nn.Module):
    """
    Single model combining YOLO + Transformer + LSTM.

    forward(sequences) with sequences: (B, T, 3, H, W)
    returns dict with per-frame boxes, class logits (YOLO head) and
    transformer/lstm-refined class logits.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        num_classes: int = len(DET_CLASSES),
        device: str | torch.device = "cpu",
        img_size: int = 416,
        feat_channels: int = 256,
        lstm_hidden: int = 256,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.num_classes = num_classes
        self.img_size = int(img_size)
        self.feat_channels = int(feat_channels)
        self.lstm_hidden = int(lstm_hidden)

        weights_path = weights_path or _select_best_weights()
        self.weights_path = weights_path

        # --- YOLO (backbone + neck + detect head), all trainable -------------
        self.yolo = YOLO(weights_path)
        self.torch_model = self.yolo.model.to(self.device)
        self.torch_model.train()

        # --- Transformer on a captured neck feature map ----------------------
        self.transformer = TransformerBlock(channels=feat_channels)

        # --- Temporal LSTM across the frame sequence -------------------------
        self.temporal_lstm = TemporalLSTM(
            input_dim=feat_channels, hidden_dim=lstm_hidden, num_layers=1
        )

        # --- Refinement head: temporal context -> refined class logits -------
        self.class_refine = nn.Linear(lstm_hidden, num_classes)

        # --- feature capture hook (neck features) ----------------------------
        self._captured: Optional[torch.Tensor] = None
        self._hook_handle = None
        self._channels: Optional[int] = None
        self._install_hook()

        self.to(self.device)

    # Override train/eval so we do NOT call self.yolo.train() (the Ultralytics
    # YOLO wrapper overrides train() to launch a full training run). We manage
    # the raw torch model and our own submodules instead.
    def train(self, mode: bool = True):
        self.training = mode
        self.transformer.train(mode)
        self.temporal_lstm.train(mode)
        self.class_refine.train(mode)
        if hasattr(self, "feat_adapt"):
            self.feat_adapt.train(mode)
        self.torch_model.train(mode)
        return self

    def eval(self):
        return self.train(False)

    # ------------------------------------------------------------------ hook
    def _install_hook(self) -> None:
        """Hook a mid/neck layer to capture feature maps for the Transformer."""
        captured = {}

        def hook_fn(module, inp, out):
            # Keep the tensor attached to the computation graph so gradients
            # flow back into the YOLO backbone during joint training.
            if isinstance(out, (list, tuple)):
                for o in out:
                    if torch.is_tensor(o):
                        captured["feat"] = o
                        return
            elif torch.is_tensor(out):
                captured["feat"] = out

        handle = None
        try:
            layers = list(self.torch_model.model)
            # Prefer a neck layer (3/4 into the model); fall back to last-3.
            idx = max(0, int(len(layers) * 0.65)) if layers else -1
            handle = layers[idx].register_forward_hook(hook_fn)
            self._hooked_index = idx
        except Exception:
            handle = None
        if handle is None and len(list(self.torch_model.model)) > 0:
            handle = list(self.torch_model.model)[-3].register_forward_hook(hook_fn)
            self._hooked_index = -3
        self._hook_handle = handle
        self._capture_box = captured

    def _remove_hook(self) -> None:
        if self._hook_handle is not None:
            try:
                self._hook_handle.remove()
            except Exception:
                pass
        self._hook_handle = None

    # ---------------------------------------------------------------- forward
    def forward(self, sequences: torch.Tensor):
        """
        Parameters
        ----------
        sequences : (B, T, 3, H, W) float tensor in [0, 1] or [0, 255].

        Returns
        -------
        dict with keys:
          - "boxes": list per batch item of (N, 4) xyxy in original image coords
          - "yolo_cls": list per batch item of (N,) class ids
          - "yolo_conf": list per batch item of (N,) confidences
          - "refined_cls": (B, num_classes) refined class logits (sequence-level)
          - "lstm_out": (B, T, lstm_hidden) temporal features per frame
        """
        if not torch.is_tensor(sequences):
            sequences = torch.tensor(sequences, device=self.device, dtype=torch.float32)
        sequences = sequences.to(self.device)

        b, t, c, h, w = sequences.shape
        flat = sequences.reshape(b * t, c, h, w)

        # Normalise if in [0,255]
        if flat.max() > 1.0:
            flat = flat / 255.0

        # One full YOLO forward over the flattened batch (single pass).
        # Captures neck features via hook AND produces detect-head predictions.
        self._captured = None
        preds = self.torch_model(flat)  # Detect-head output (list of 3 tensors for v8n)

        feat = self._captured  # (B*T, C, Hf, Wf) captured by hook
        if feat is None:
            # Fallback: run a light feature extraction if hook missed.
            feat = flat.mean(dim=1, keepdim=True).expand(-1, self.feat_channels, -1, -1)

        # Normalise captured feature channels to feat_channels via 1x1 conv if needed.
        if feat.dim() == 4:
            f_c = feat.shape[1]
            if f_c != self.feat_channels:
                if not hasattr(self, "feat_adapt"):
                    self.feat_adapt = nn.Conv2d(f_c, self.feat_channels, kernel_size=1).to(self.device)
                feat = self.feat_adapt(feat)
            # Pool to a small fixed spatial grid so Transformer self-attention
            # (which is O((H*W)^2)) stays cheap regardless of hook layer size.
            feat = F.adaptive_avg_pool2d(feat, (16, 16))  # (B*T, C, 16, 16) -> 256 tokens

        # Transformer over the captured feature map.
        trans_feat = self.transformer(feat)  # (B*T, C, 16, 16)

        # Pool to a vector per frame -> (B*T, C) -> (B, T, C)
        pooled = F.adaptive_avg_pool2d(trans_feat, 1).flatten(1)  # (B*T, C)
        seq = pooled.reshape(b, t, self.feat_channels)  # (B, T, C)

        # Temporal LSTM across the sequence.
        lstm_full, (h_n, c_n) = self.temporal_lstm.lstm(seq)  # (B, T, hidden)
        lstm_out = lstm_full                                    # per-frame features (B, T, hidden)
        last_hidden = lstm_full[:, -1, :]                       # (B, hidden) sequence context

        # Refined class logits (sequence-level) from temporal context.
        refined_cls = self.class_refine(last_hidden)  # (B, num_classes)

        # --- Build per-frame box detections from YOLO Detect-head output -----
        # preds is version-dependent; decode conservatively.
        boxes, yolo_cls, yolo_conf = self._decode_preds(preds, (b, t), (h, w))

        return {
            "boxes": boxes,
            "yolo_cls": yolo_cls,
            "yolo_conf": yolo_conf,
            "refined_cls": refined_cls,
            "lstm_out": lstm_out,
        }

    # ----------------------------------------------------------- decode preds
    def _decode_preds(self, preds, batch_shape: Tuple[int, int], img_hw: Tuple[int, int]):
        """Best-effort decode of YOLO Detect-head output into per-frame boxes."""
        b, t = batch_shape
        ih, iw = img_hw
        boxes = [[] for _ in range(b)]
        yolo_cls = [[] for _ in range(b)]
        yolo_conf = [[] for _ in range(b)]

        # Ultralytics v8 Detect head returns a list of 3 tensors (one per scale)
        # each shaped (B*T, anchors*(4+1+nc), H, W) or already decoded (B*T, N, 6).
        if not isinstance(preds, (list, tuple)):
            preds = [preds]

        # Try to detect decoded shape: (B*T, N, 6) where last = x,y,x,y,conf,cls
        decoded = None
        for p in preds:
            if torch.is_tensor(p) and p.dim() == 3 and p.shape[-1] >= 6:
                decoded = p
                break

        if decoded is not None:
            n_frames = b * t
            # decoded: (n_frames, N, >=6)
            for fi in range(n_frames):
                row = decoded[fi]
                xyxy = row[:, 0:4]
                conf = row[:, 4] if row.shape[1] > 4 else torch.ones(row.shape[0], device=row.device)
                cls = row[:, 5].long() if row.shape[1] > 5 else torch.zeros(row.shape[0], dtype=torch.long, device=row.device)
                bi = fi // t
                boxes[bi].append(xyxy.detach())
                yolo_cls[bi].append(cls.detach())
                yolo_conf[bi].append(conf.detach())

        # Concatenate per batch item.
        for bi in range(b):
            if boxes[bi]:
                boxes[bi] = torch.cat(boxes[bi], dim=0)
                yolo_cls[bi] = torch.cat(yolo_cls[bi], dim=0)
                yolo_conf[bi] = torch.cat(yolo_conf[bi], dim=0)
            else:
                boxes[bi] = torch.zeros((0, 4), device=self.device)
                yolo_cls[bi] = torch.zeros((0,), dtype=torch.long, device=self.device)
                yolo_conf[bi] = torch.zeros((0,), device=self.device)

        return boxes, yolo_cls, yolo_conf

    # ---------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, img_bgr, conf: float = 0.25, imgsz: int = 416, session_id: str = "default"):
        """Run the trained YOLO (part of the unified model) on a BGR image.

        Returns a list with one ultralytics Results object (`.boxes` with
        `.xyxy`, `.conf`, `.cls`), matching what ``server/infer_api.py`` expects.
        """
        self.eval()
        res = self.yolo.predict(
            source=img_bgr, conf=conf, imgsz=int(imgsz), verbose=False
        )[0]
        return [res]

    def reset_session(self, session_id: str = "default") -> None:
        self.temporal_lstm.lstm.flatten_parameters()

    def trainable_parameters(self):
        return list(self.parameters())

    def __del__(self):
        self._remove_hook()
