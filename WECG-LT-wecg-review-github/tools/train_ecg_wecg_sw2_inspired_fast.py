#!/usr/bin/env python3
"""Fast WECG-SW2-inspired QRS-aligned tiny-CNN screen on Chapman Lead II."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, find_peaks, sosfiltfilt
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "data/ecg_csn/cache_chapman_250hz")
    p.add_argument("--train-manifest", type=Path, default=ROOT / "outputs/rhythmtail_lt/splits/chapman_train.txt")
    p.add_argument("--validation-manifest", type=Path, default=ROOT / "outputs/rhythmtail_lt/splits/chapman_validation.txt")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--feature-workers", type=int, default=16)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260720)
    return p.parse_args()


def read_ids(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def qrs_peaks(x: np.ndarray, sos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(x, dtype=np.float32)
    filtered = sosfiltfilt(sos, raw)
    derivative = np.diff(filtered, prepend=filtered[0])
    envelope = np.convolve(derivative * derivative, np.ones(30, dtype=np.float32) / 30, mode="same")
    candidates, _ = find_peaks(
        envelope,
        distance=55,
        height=float(np.percentile(envelope, 55)),
        prominence=max(float(np.std(envelope)) * 0.35, 1e-10),
    )
    refined: list[int] = []
    for peak in candidates:
        lo, hi = max(0, int(peak) - 18), min(len(filtered), int(peak) + 19)
        refined.append(lo + int(np.argmax(np.abs(filtered[lo:hi]))))
    accepted: list[int] = []
    for peak in sorted(set(refined)):
        if not accepted or peak - accepted[-1] >= 45:
            accepted.append(peak)
    return raw, np.asarray(accepted, dtype=np.int64)


def resample_sequence(values: np.ndarray, length: int = 128) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(length, dtype=np.float32)
    if len(values) == 1:
        return np.full(length, float(values[0]), dtype=np.float32)
    return np.interp(
        np.linspace(0, len(values) - 1, length),
        np.arange(len(values)),
        values,
    ).astype(np.float32)


def organize_signal(signal: np.ndarray, sos: np.ndarray) -> np.ndarray:
    raw, peaks = qrs_peaks(signal, sos)
    centered = raw - float(np.median(raw))
    scale = max(float(np.percentile(np.abs(centered), 99)), 0.05)
    normalized = np.clip(centered / scale, -3.0, 3.0)
    beats = [normalized[p - 48 : p + 80] for p in peaks if p >= 48 and p + 80 <= len(raw)]
    if beats:
        stack = np.stack(beats).astype(np.float32)
        median_beat = np.median(stack, axis=0).astype(np.float32)
        spread_beat = np.std(stack, axis=0).astype(np.float32)
    else:
        median_beat = np.zeros(128, dtype=np.float32)
        spread_beat = np.zeros(128, dtype=np.float32)
    rr = np.diff(peaks).astype(np.float32) / 250.0
    rr = rr[(rr >= 0.28) & (rr <= 2.0)]
    drr = np.abs(np.diff(rr))
    rr_track = np.clip((resample_sequence(rr) - 0.8) / 0.4, -2.5, 3.0)
    drr_track = np.clip(resample_sequence(drr) / 0.4, 0.0, 3.0)
    count_track = np.full(128, min(len(peaks), 30) / 20.0, dtype=np.float32)
    return np.stack([median_beat, spread_beat, rr_track, drr_track, count_track]).astype(np.float32)


def build_features(args: argparse.Namespace) -> dict[str, np.ndarray]:
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "qrs_organized_features.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    metadata = json.loads((args.cache / "metadata.json").read_text(encoding="utf-8"))
    signals = np.load(args.cache / metadata["files"]["II"], mmap_mode="r")
    sos = butter(2, [5.0, 20.0], btype="bandpass", fs=250, output="sos")
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.feature_workers) as pool:
        values = np.stack(list(pool.map(lambda x: organize_signal(x, sos), signals, chunksize=32)))
    result = {
        "record_ids": np.asarray(metadata["record_ids"]),
        "targets": np.asarray(metadata["targets"], dtype=np.int64),
        "values": values,
    }
    np.savez_compressed(path, **result)
    print(f"[QRS] features={values.shape} elapsed={time.time()-started:.2f}s", flush=True)
    return result


class WECGInspiredTiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(5, 12, 7, stride=2, padding=3)
        self.conv2 = nn.Conv1d(12, 16, 5, stride=2, padding=2)
        self.conv3 = nn.Conv1d(16, 20, 3, padding=1)
        self.fc = nn.Linear(40, 32)
        self.out = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.out(self.dropout(torch.relu(self.fc(x)))).squeeze(1)


def metrics(targets: np.ndarray, probs: np.ndarray) -> dict[str, float | int]:
    best = None
    for threshold in np.linspace(0.05, 0.95, 181):
        pred = probs >= threshold
        tp = int(np.sum(pred & (targets == 1)))
        tn = int(np.sum(~pred & (targets == 0)))
        fp = int(np.sum(pred & (targets == 0)))
        fn = int(np.sum(~pred & (targets == 1)))
        accuracy = (tp + tn) / len(targets)
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        pp = tp / max(tp + fp, 1)
        pn = tn / max(tn + fn, 1)
        f1p = 2 * pp * sensitivity / max(pp + sensitivity, 1e-12)
        f1n = 2 * pn * specificity / max(pn + specificity, 1e-12)
        row = {"threshold": float(threshold), "accuracy": float(accuracy), "sensitivity": float(sensitivity), "specificity": float(specificity), "macro_f1": float((f1p + f1n) / 2), "tp": tp, "tn": tn, "fp": fp, "fn": fn}
        if best is None or (row["accuracy"], row["macro_f1"]) > (best["accuracy"], best["macro_f1"]):
            best = row
    return best


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float | int]:
    model.eval(); ys = []; ps = []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu().numpy()); ys.append(y.numpy())
    return metrics(np.concatenate(ys).astype(np.int64), np.concatenate(ps))


def main() -> int:
    args = parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    payload = build_features(args)
    ids = [str(x) for x in payload["record_ids"]]; lookup = {x: i for i, x in enumerate(ids)}
    def make(path: Path) -> TensorDataset:
        ix = np.asarray([lookup[x] for x in read_ids(path)])
        return TensorDataset(torch.from_numpy(payload["values"][ix]), torch.from_numpy(payload["targets"][ix]).float())
    train = make(args.train_manifest); val = make(args.validation_manifest)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size * 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WECGInspiredTiny().to(device); params = sum(p.numel() for p in model.parameters())
    train_targets = np.asarray([int(y) for _, y in train]); positive = float(train_targets.sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(math.sqrt((len(train)-positive)/positive), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best_acc = -1.0; stale = 0; best = {}; started = time.time()
    print(f"[MODEL] params={params} device={device} train={len(train)} val={len(val)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True); logits = model(x.to(device)); loss = criterion(logits, y.to(device)); loss.backward(); optimizer.step(); total += float(loss.detach()) * len(y)
        scheduler.step(); row = evaluate(model, val_loader, device)
        print(f"[EPOCH {epoch:02d}] loss={total/len(train):.5f} acc={100*row['accuracy']:.4f}% sens={100*row['sensitivity']:.2f}% spec={100*row['specificity']:.2f}% th={row['threshold']:.3f}", flush=True)
        if row["accuracy"] > best_acc:
            best_acc = row["accuracy"]; stale = 0
            best = {"epoch": epoch, "metrics": row, "parameters": params, "elapsed_seconds": time.time()-started, "device": str(device), "claim": "WECG-SW2-inspired core mechanism; not an exact proprietary implementation"}
            torch.save({"model": model.state_dict(), **best}, args.output / "best.pt")
            (args.output / "summary.json").write_text(json.dumps(best, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else: stale += 1
        if epoch >= 15 and stale >= 8: break
    print(json.dumps(best, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

