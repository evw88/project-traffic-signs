"""
Unified training: YOLO backbone + Transformer + LSTM as ONE model.

Trains UnifiedTrafficSignModel end-to-end with a single AdamW optimizer over
ALL parameters (YOLO + Transformer + LSTM).

You can train on labeled images AND unlabeled video at the same time:
  - Labeled images (database/car/train)  -> supervised loss
    (class BCE + box smooth-L1 + temporal smoothness)
  - Unlabeled video (database/video.mp4) -> self-supervised loss
    (temporal consistency of LSTM features + entropy minimization on class logits)

Usage:
    # images only
    python train_unified.py --epochs 5 --seq_len 4 --imgsz 320 --batch 2 --device cpu --save unified.pt

    # images + video together (recommended)
    python train_unified.py --epochs 5 --seq_len 4 --imgsz 320 --batch 2 \
        --video database/video.mp4 --device cpu --save unified.pt
"""
from __future__ import annotations

import argparse
import glob
import os
from itertools import cycle
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from yolo_tl_model.unified_model import UnifiedTrafficSignModel, DET_CLASSES

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- labeled image dataset
class SignSequenceDataset(Dataset):
    """
    Builds temporal sequences from individual training images (YOLO labels).

    Images are sorted by name and grouped into non-overlapping windows of
    ``seq_len`` frames to simulate a short video clip.
    """

    def __init__(self, images_dir: str, labels_dir: str, seq_len: int = 4,
                 imgsz: int = 320, num_classes: int = 15, max_sequences=None):
        self.img_paths = sorted(glob.glob(os.path.join(images_dir, "*.*")))
        self.img_paths = [p for p in self.img_paths
                          if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        self.labels_dir = labels_dir
        self.seq_len = seq_len
        self.imgsz = imgsz
        self.num_classes = num_classes

        self.sequences = []
        for i in range(0, len(self.img_paths) - seq_len + 1, seq_len):
            self.sequences.append(self.img_paths[i:i + seq_len])
        if max_sequences is not None:
            self.sequences = self.sequences[:max_sequences]
        if not self.sequences:
            self.sequences = [[self.img_paths[0]] * seq_len] if self.img_paths else []

    def __len__(self):
        return len(self.sequences)

    def _load_labels(self, img_path: str):
        stem = Path(img_path).stem
        txt_path = os.path.join(self.labels_dir, stem + ".txt")
        classes, boxes = [], []
        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls = int(float(parts[0]))
                    xc, yc, ww, hh = map(float, parts[1:5])
                    classes.append(cls)
                    boxes.append([xc - ww / 2, yc - hh / 2, xc + ww / 2, yc + hh / 2])
        return classes, boxes

    def __getitem__(self, idx):
        frame_paths = self.sequences[idx]
        frames, frame_classes, frame_boxes = [], [], []
        for p in frame_paths:
            im = cv2.imread(p)
            if im is None:
                im = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
            frames.append(im)
            classes, boxes = self._load_labels(p)
            frame_classes.append(classes)
            frame_boxes.append(boxes)

        frames = np.stack(frames, axis=0).astype(np.float32) / 255.0
        frames = frames.transpose(0, 3, 1, 2)  # (T, 3, H, W)

        gt_cls = np.zeros((self.seq_len, self.num_classes), dtype=np.float32)
        for fi, classes in enumerate(frame_classes):
            for cls in classes:
                if 0 <= cls < self.num_classes:
                    gt_cls[fi, cls] = 1.0

        return {
            "frames": torch.from_numpy(frames),
            "gt_cls": torch.from_numpy(gt_cls),
            "gt_boxes": frame_boxes,   # list per frame of (K,4) normalized xyxy
        }


# --------------------------------------------------------------------------- unlabeled video dataset
class VideoSequenceDataset(Dataset):
    """
    Builds temporal sequences from an unlabeled video file.

    Reads ``seq_len`` consecutive frames per sequence, strided so sequences
    don't overlap. No labels are required — used for self-supervised
    temporal-consistency training.
    """

    def __init__(self, video_path: str, seq_len: int = 4, imgsz: int = 320,
                 max_sequences=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        frames = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            im = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
            frames.append(im)
        cap.release()
        if not frames:
            raise ValueError(f"no frames decoded from {video_path}")
        self.frames = np.stack(frames, axis=0).astype(np.float32) / 255.0
        self.frames = self.frames.transpose(0, 3, 1, 2)  # (N, 3, H, W)
        self.seq_len = seq_len

        self.sequences = []
        for i in range(0, len(self.frames) - seq_len + 1, seq_len):
            self.sequences.append(list(range(i, i + seq_len)))
        if max_sequences is not None:
            self.sequences = self.sequences[:max_sequences]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        idxs = self.sequences[idx]
        frames = self.frames[idxs]  # (T, 3, H, W)
        return {"frames": torch.from_numpy(frames)}


# --------------------------------------------------------------------------- collates
def collate_labeled(batch):
    frames = torch.stack([b["frames"] for b in batch], dim=0)      # (B, T, 3, H, W)
    gt_cls = torch.stack([b["gt_cls"] for b in batch], dim=0)      # (B, T, num_classes)
    gt_boxes = [b["gt_boxes"] for b in batch]                      # list per batch item
    return frames, gt_cls, gt_boxes


def collate_unlabeled(batch):
    frames = torch.stack([b["frames"] for b in batch], dim=0)      # (B, T, 3, H, W)
    return frames


# --------------------------------------------------------------------------- losses
def smooth_l1(input, target, beta=1.0):
    diff = input - target
    cond = diff.abs() < beta
    loss = torch.where(cond, 0.5 * diff.pow(2) / beta, diff.abs() - 0.5 * beta)
    return loss.mean() if loss.numel() else loss.sum() * 0.0


def supervised_loss(model_out, gt_cls, gt_boxes):
    """
    Labeled-image loss:
      - cls_loss : BCE between refined class logits and multi-hot GT classes.
      - box_loss : Smooth L1 between predicted boxes and matched GT boxes.
      - temp_loss: temporal smoothness of LSTM outputs.
    """
    refined_cls = model_out["refined_cls"]     # (B, num_classes)
    lstm_out = model_out["lstm_out"]           # (B, T, hidden)
    boxes = model_out["boxes"]                 # list per batch item

    b, nc = refined_cls.shape
    device = refined_cls.device
    t = lstm_out.shape[1]

    gt_seq = gt_cls.max(dim=1)[0].to(device)   # (B, num_classes) union over clip
    cls_loss = F.binary_cross_entropy_with_logits(refined_cls, gt_seq)

    box_loss = torch.zeros((), device=device)
    n_box_terms = 0
    for bi in range(b):
        pred_boxes = boxes[bi]
        gts = gt_boxes[bi]
        all_gt = []
        for frame_gts in gts:
            if frame_gts:
                all_gt.append(torch.tensor(frame_gts, device=device, dtype=torch.float32))
        if not all_gt or pred_boxes.shape[0] == 0:
            continue
        all_gt = torch.cat(all_gt, dim=0)
        if pred_boxes.shape[0] > 0:
            pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
            pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
            gt_cx = (all_gt[:, 0] + all_gt[:, 2]) / 2
            gt_cy = (all_gt[:, 1] + all_gt[:, 3]) / 2
            dist = (pred_cx.unsqueeze(0) - gt_cx.unsqueeze(1)).pow(2) + \
                   (pred_cy.unsqueeze(0) - gt_cy.unsqueeze(1)).pow(2)
            nearest_pred = dist.argmin(dim=1)
            matched = pred_boxes[nearest_pred]
            box_loss = box_loss + smooth_l1(matched, all_gt)
            n_box_terms += 1
    if n_box_terms > 0:
        box_loss = box_loss / n_box_terms

    temp_loss = torch.zeros((), device=device)
    if t > 1:
        temp_loss = F.mse_loss(lstm_out[:, 1:, :], lstm_out[:, :-1, :])

    total = cls_loss + 1.0 * box_loss + 0.1 * temp_loss
    return total, {"cls": cls_loss.item(), "box": float(box_loss), "temp": temp_loss.item()}


def video_loss(model_out):
    """
    Self-supervised loss on unlabeled video:
      - temporal consistency: consecutive LSTM features should be similar
      - entropy minimization: refined class logits should be confident
    """
    lstm_out = model_out["lstm_out"]      # (B, T, hidden)
    refined_cls = model_out["refined_cls"]  # (B, num_classes)

    temp_loss = torch.zeros((), device=lstm_out.device)
    if lstm_out.shape[1] > 1:
        temp_loss = F.mse_loss(lstm_out[:, 1:, :], lstm_out[:, :-1, :])

    # Entropy minimization on sequence-level class logits.
    probs = torch.softmax(refined_cls, dim=-1)
    probs = probs.clamp(min=1e-8)
    ent_loss = -(probs * torch.log(probs)).sum(dim=-1).mean()

    total = 0.1 * temp_loss + 0.1 * ent_loss
    return total, {"temp": temp_loss.item(), "ent": ent_loss.item()}


# --------------------------------------------------------------------------- training
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="database/car", help="labeled dataset root")
    parser.add_argument("--video", default=None, help="unlabeled video path, e.g. database/video.mp4")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seq_len", type=int, default=4, help="frames per sequence")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", default="unified_traffic_sign.pt")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--video_weight", type=float, default=1.0,
                        help="multiplier for the self-supervised video loss")
    args = parser.parse_args()

    device = torch.device(args.device)

    model = UnifiedTrafficSignModel(
        weights_path=None,
        num_classes=len(DET_CLASSES),
        device=device,
        img_size=args.imgsz,
    )
    model.train()

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)

    # ---- labeled images ----
    images_dir = str(ROOT / args.data / "train" / "images")
    labels_dir = str(ROOT / args.data / "train" / "labels")
    ds_img = SignSequenceDataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        seq_len=args.seq_len,
        imgsz=args.imgsz,
        num_classes=len(DET_CLASSES),
        max_sequences=args.max_sequences,
    )
    dl_img = DataLoader(ds_img, batch_size=args.batch, shuffle=True, collate_fn=collate_labeled)
    img_iter = cycle(dl_img) if len(dl_img) > 0 else None

    # ---- unlabeled video ----
    vid_iter = None
    if args.video:
        ds_vid = VideoSequenceDataset(
            video_path=str(ROOT / args.video) if not os.path.isabs(args.video) else args.video,
            seq_len=args.seq_len,
            imgsz=args.imgsz,
            max_sequences=args.max_sequences,
        )
        dl_vid = DataLoader(ds_vid, batch_size=args.batch, shuffle=True, collate_fn=collate_unlabeled)
        vid_iter = cycle(dl_vid) if len(dl_vid) > 0 else None
        print(f"Video sequences: {len(ds_vid)}")

    print(f"Unified model: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Image sequences: {len(ds_img)} | device: {device} | epochs: {args.epochs}")
    print(f"Training on {'images + video' if vid_iter else 'images only'}")

    for ep in range(1, args.epochs + 1):
        running = {"cls": 0.0, "box": 0.0, "temp": 0.0, "ent": 0.0}
        n_img = 0
        n_vid = 0

        # Alternate: one supervised (image) step, one self-supervised (video) step.
        steps = max(len(dl_img), len(dl_vid) if vid_iter else 0)
        for _ in range(steps):
            # --- supervised step on labeled images ---
            if img_iter is not None:
                opt.zero_grad()
                frames, gt_cls, gt_boxes = next(img_iter)
                out = model(frames)
                loss, parts = supervised_loss(out, gt_cls, gt_boxes)
                loss.backward()
                for k in ("cls", "box", "temp"):
                    running[k] += parts[k]
                n_img += 1
                opt.step()

            # --- self-supervised step on unlabeled video ---
            if vid_iter is not None:
                opt.zero_grad()
                frames = next(vid_iter)
                out = model(frames)
                loss, parts = video_loss(out)
                (args.video_weight * loss).backward()
                running["ent"] += parts["ent"]
                running["temp"] += parts["temp"]
                n_vid += 1
                opt.step()

        denom = max(n_img, 1)
        avg = {k: v / denom for k, v in running.items()}
        print(f"epoch {ep}/{args.epochs} "
              f"steps_img={n_img} steps_vid={n_vid} "
              f"loss_cls={avg['cls']:.4f} loss_box={avg['box']:.4f} "
              f"loss_temp={avg['temp']:.4f} loss_ent={avg['ent']:.4f}")

    ckpt = {
        "model_state_dict": model.state_dict(),
        "num_classes": len(DET_CLASSES),
        "imgsz": args.imgsz,
        "seq_len": args.seq_len,
        "classes": DET_CLASSES,
        "trained_on": {"images": len(ds_img), "video": args.video is not None},
    }
    torch.save(ckpt, args.save)
    print(f"Saved unified model to {args.save}")


if __name__ == "__main__":
    main()
