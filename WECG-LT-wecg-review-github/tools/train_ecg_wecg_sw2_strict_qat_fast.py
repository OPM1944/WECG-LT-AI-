#!/usr/bin/env python3
"""Fast fixed-scale uint4 QAT for the WECG-SW2-inspired tiny CNN.

The first signed feature tensor is represented exactly with dual rails. Every
learned Conv/Linear then receives unsigned uint4 activations and per-output
signed int4 weights; bias is quantized with the same optical column scale.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_ecg_wecg_sw2_inspired_fast import WECGInspiredTiny, metrics, read_ids


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=ROOT / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/best.pt")
    p.add_argument("--train-manifest", type=Path, default=ROOT / "outputs/rhythmtail_lt/splits/chapman_train.txt")
    p.add_argument("--validation-manifest", type=Path, default=ROOT / "outputs/rhythmtail_lt/splits/chapman_validation.txt")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/rhythmtail_lt/wecg_sw2_strict_qat_20260720")
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--calibration-samples", type=int, default=2048)
    p.add_argument("--activation-quantile", type=float, default=0.999)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260720)
    return p.parse_args()


def fake_uint4(x: torch.Tensor, scale: float) -> torch.Tensor:
    if torch.any(x.detach() < -1e-6):
        raise ValueError("uint4 activation received a negative value")
    scale_t = torch.as_tensor(scale, dtype=x.dtype, device=x.device)
    deq = torch.clamp(torch.round(x / scale_t), 0, 15) * scale_t
    return x + (deq - x).detach()


def quantize_weight_bias(
    weight: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out_channels = int(weight.shape[0])
    flat = weight.reshape(out_channels, -1).t().contiguous()
    matrix = torch.cat([flat, bias.reshape(1, -1)], dim=0)
    scale = matrix.detach().abs().amax(dim=0).clamp_min(1e-7) / 7.0
    deq = torch.clamp(torch.round(matrix / scale.reshape(1, -1)), -8, 7)
    deq = deq * scale.reshape(1, -1)
    quantized = matrix + (deq - matrix).detach()
    return quantized[:-1].t().reshape_as(weight).contiguous(), quantized[-1]


def qconv1d(
    x: torch.Tensor,
    layer: nn.Conv1d,
    *,
    scale: float,
    first_dual_rail: bool = False,
) -> torch.Tensor:
    if first_dual_rail:
        x = torch.cat([torch.relu(x), torch.relu(-x)], dim=1)
        weight = torch.cat([layer.weight, -layer.weight], dim=1)
    else:
        weight = layer.weight
    x = fake_uint4(x, scale)
    weight_q, bias_q = quantize_weight_bias(weight, layer.bias)
    return F.conv1d(
        x,
        weight_q,
        bias_q,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
    )


def qlinear(x: torch.Tensor, layer: nn.Linear, *, scale: float) -> torch.Tensor:
    x = fake_uint4(x, scale)
    weight_q, bias_q = quantize_weight_bias(layer.weight, layer.bias)
    return F.linear(x, weight_q, bias_q)


def strict_forward(
    model: WECGInspiredTiny,
    x: torch.Tensor,
    scales: dict[str, float],
) -> torch.Tensor:
    x = torch.relu(qconv1d(x, model.conv1, scale=scales["input"], first_dual_rail=True))
    x = torch.relu(qconv1d(x, model.conv2, scale=scales["conv1"]))
    x = torch.relu(qconv1d(x, model.conv3, scale=scales["conv2"]))
    x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
    x = torch.relu(qlinear(x, model.fc, scale=scales["pooled"]))
    return qlinear(x, model.out, scale=scales["fc"]).squeeze(1)


def sample_flat(x: torch.Tensor, limit: int = 250_000) -> torch.Tensor:
    value = x.detach().flatten().to("cpu", torch.float32)
    if value.numel() <= limit:
        return value
    step = max(value.numel() // limit, 1)
    return value[::step][:limit]


@torch.no_grad()
def calibrate(
    model: WECGInspiredTiny,
    loader: DataLoader,
    device: torch.device,
    *,
    max_samples: int,
    quantile: float,
) -> dict[str, float]:
    model.eval()
    collected: dict[str, list[torch.Tensor]] = {
        "input": [], "conv1": [], "conv2": [], "pooled": [], "fc": []
    }
    seen = 0
    for x, _ in loader:
        x = x.to(device)
        collected["input"].append(sample_flat(torch.cat([torch.relu(x), torch.relu(-x)], dim=1)))
        h1 = torch.relu(model.conv1(x)); collected["conv1"].append(sample_flat(h1))
        h2 = torch.relu(model.conv2(h1)); collected["conv2"].append(sample_flat(h2))
        h3 = torch.relu(model.conv3(h2))
        pooled = torch.cat([h3.mean(dim=-1), h3.amax(dim=-1)], dim=1)
        collected["pooled"].append(sample_flat(pooled))
        hidden = torch.relu(model.fc(pooled)); collected["fc"].append(sample_flat(hidden))
        seen += len(x)
        if seen >= max_samples:
            break
    scales: dict[str, float] = {}
    for name, chunks in collected.items():
        values = torch.cat(chunks)
        high = float(torch.quantile(values, quantile).item())
        scales[name] = max(high / 15.0, 1e-6)
    return scales


@torch.no_grad()
def evaluate(
    model: WECGInspiredTiny,
    loader: DataLoader,
    device: torch.device,
    scales: dict[str, float],
) -> dict[str, float | int]:
    model.eval(); ys: list[np.ndarray] = []; ps: list[np.ndarray] = []
    for x, y in loader:
        logits = strict_forward(model, x.to(device), scales)
        ps.append(torch.sigmoid(logits).cpu().numpy()); ys.append(y.numpy())
    return metrics(np.concatenate(ys).astype(np.int64), np.concatenate(ps))


def main() -> int:
    args = parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    payload = np.load(args.features)
    ids = [str(x) for x in payload["record_ids"]]
    lookup = {record_id: index for index, record_id in enumerate(ids)}

    def dataset(manifest: Path) -> TensorDataset:
        indices = np.asarray([lookup[x] for x in read_ids(manifest)], dtype=np.int64)
        return TensorDataset(
            torch.from_numpy(payload["values"][indices]).float(),
            torch.from_numpy(payload["targets"][indices]).float(),
        )

    train = dataset(args.train_manifest); validation = dataset(args.validation_manifest)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    calibration_loader = DataLoader(train, batch_size=args.batch_size, shuffle=False)
    validation_loader = DataLoader(validation, batch_size=args.batch_size * 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = WECGInspiredTiny().to(device); student.load_state_dict(checkpoint["model"])
    teacher = copy.deepcopy(student).eval(); teacher.requires_grad_(False)
    scales = calibrate(
        teacher,
        calibration_loader,
        device,
        max_samples=args.calibration_samples,
        quantile=args.activation_quantile,
    )
    ptq = evaluate(student, validation_loader, device, scales)
    print(f"[CAL] scales={json.dumps(scales)}", flush=True)
    print(f"[PTQ] acc={100*float(ptq['accuracy']):.4f}% sens={100*float(ptq['sensitivity']):.2f}%", flush=True)

    labels = train.tensors[1].numpy(); positives = float(labels.sum())
    pos_weight = torch.tensor(math.sqrt((len(train) - positives) / positives), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best_acc = float(ptq["accuracy"]); best_metrics = ptq; best_epoch = 0
    best_state = copy.deepcopy(student.state_dict()); started = time.time(); stale = 0
    for epoch in range(1, args.epochs + 1):
        student.train(); total = 0.0
        for x, y in train_loader:
            x = x.to(device); y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            strict_logits = strict_forward(student, x, scales)
            with torch.no_grad():
                teacher_logits = teacher(x)
            hard = criterion(strict_logits, y)
            distill = F.smooth_l1_loss(strict_logits, teacher_logits)
            loss = hard + 0.12 * distill
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(y)
        scheduler.step()
        row = evaluate(student, validation_loader, device, scales)
        print(
            f"[QAT {epoch:02d}] loss={total/len(train):.5f} "
            f"acc={100*float(row['accuracy']):.4f}% sens={100*float(row['sensitivity']):.2f}% "
            f"th={float(row['threshold']):.3f}",
            flush=True,
        )
        if float(row["accuracy"]) > best_acc:
            best_acc = float(row["accuracy"]); best_metrics = row; best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict()); stale = 0
        else:
            stale += 1
        if epoch >= 16 and stale >= 10:
            break

    result = {
        "format": "ecg_wecg_sw2_inspired_fixed_uint4_qat_v1",
        "claim": "strict fake uint4 screen; native LTsim has not yet been run",
        "parameters": sum(parameter.numel() for parameter in student.parameters()),
        "activation_quantile": args.activation_quantile,
        "activation_scales": scales,
        "ptq_metrics": ptq,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    torch.save({"model": best_state, **result}, args.output / "best.pt")
    (args.output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
