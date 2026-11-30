#!/usr/bin/env python3
"""Fixed-scale uint4 QAT for one candidate from the WECG architecture grid."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from train_ecg_wecg_arch_grid_fast import WECGGridNet  # noqa: E402
from train_ecg_wecg_sw2_inspired_fast import metrics, read_ids  # noqa: E402
from train_ecg_wecg_sw2_strict_qat_fast import (  # noqa: E402
    fake_uint4,
    quantize_weight_bias,
    sample_flat,
)


SPECS = {
    "s3": ((12, 16, 20), 32, 1),
    "m4": ((16, 24, 32, 32), 40, 1),
    "l3": ((20, 32, 40), 48, 1),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(); p.add_argument("--variant", choices=tuple(SPECS), required=True)
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--threads", type=int, default=8)
    p.add_argument("--activation-quantile", type=float, default=0.999); p.add_argument("--seed", type=int, default=20260720)
    p.add_argument("--source-checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    return p.parse_args()


def qconv(x: torch.Tensor, layer: torch.nn.Conv1d, scale: float, first: bool) -> torch.Tensor:
    weight = layer.weight
    if first:
        x = torch.cat([torch.relu(x), torch.relu(-x)], dim=1); weight = torch.cat([weight, -weight], dim=1)
    x = fake_uint4(x, scale); weight_q, bias_q = quantize_weight_bias(weight, layer.bias)
    return F.conv1d(x, weight_q, bias_q, stride=layer.stride, padding=layer.padding, dilation=layer.dilation)


def qlinear(x: torch.Tensor, layer: torch.nn.Linear, scale: float) -> torch.Tensor:
    x = fake_uint4(x, scale); weight_q, bias_q = quantize_weight_bias(layer.weight, layer.bias)
    return F.linear(x, weight_q, bias_q)


def strict_forward(model: WECGGridNet, x: torch.Tensor, scales: dict[str, float]) -> torch.Tensor:
    for index, layer in enumerate(model.convs):
        key = "input" if index == 0 else f"conv{index}"
        x = torch.relu(qconv(x, layer, scales[key], index == 0))
    x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
    x = torch.relu(qlinear(x, model.fc, scales["pooled"]))
    return qlinear(x, model.out, scales["fc"]).squeeze(1)


@torch.no_grad()
def calibrate(model: WECGGridNet, loader: DataLoader, quantile: float) -> dict[str, float]:
    values: dict[str, list[torch.Tensor]] = {"input": [], "pooled": [], "fc": []}
    for index in range(1, len(model.convs)):
        values[f"conv{index}"] = []
    seen = 0; model.eval()
    for x, _ in loader:
        values["input"].append(sample_flat(torch.cat([torch.relu(x), torch.relu(-x)], dim=1)))
        for index, layer in enumerate(model.convs):
            x = torch.relu(layer(x))
            if index + 1 < len(model.convs): values[f"conv{index+1}"].append(sample_flat(x))
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1); values["pooled"].append(sample_flat(pooled))
        values["fc"].append(sample_flat(torch.relu(model.fc(pooled))))
        seen += len(x)
        if seen >= 2048: break
    return {name: max(float(torch.quantile(torch.cat(chunks), quantile))/15.0, 1e-6) for name, chunks in values.items()}


@torch.no_grad()
def evaluate(model: WECGGridNet, loader: DataLoader, scales: dict[str, float]) -> dict:
    model.eval(); ys=[]; ps=[]
    for x,y in loader:
        ps.append(torch.sigmoid(strict_forward(model,x,scales)).numpy()); ys.append(y.numpy())
    return metrics(np.concatenate(ys).astype(np.int64), np.concatenate(ps))


def main() -> int:
    args=parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(args.threads)
    root=ROOT/"outputs/rhythmtail_lt"; data=np.load(root/"wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz")
    ids=[str(x) for x in data["record_ids"]]; lookup={x:i for i,x in enumerate(ids)}
    def make(path: Path) -> TensorDataset:
        ix=np.asarray([lookup[x] for x in read_ids(path)]); return TensorDataset(torch.from_numpy(data["values"][ix]).float(),torch.from_numpy(data["targets"][ix]).float())
    train=make(root/"splits/chapman_train.txt"); val=make(root/"splits/chapman_validation.txt")
    train_loader=DataLoader(train,batch_size=256,shuffle=True); cal_loader=DataLoader(train,batch_size=256); val_loader=DataLoader(val,batch_size=512)
    widths,fc_width,dilation=SPECS[args.variant]; student=WECGGridNet(widths,fc_width,dilation)
    source_path = args.source_checkpoint or root/f"wecg_arch_grid_20260720/{args.variant}/best.pt"
    source=torch.load(source_path,map_location="cpu",weights_only=False); student.load_state_dict(source["model"])
    teacher=copy.deepcopy(student).eval(); teacher.requires_grad_(False); scales=calibrate(teacher,cal_loader,args.activation_quantile)
    ptq=evaluate(student,val_loader,scales); labels=train.tensors[1].numpy(); positive=float(labels.sum())
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(math.sqrt((len(train)-positive)/positive)))
    optimizer=torch.optim.AdamW(student.parameters(),lr=4e-4,weight_decay=5e-5); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    best=ptq; best_epoch=0; best_state=copy.deepcopy(student.state_dict()); started=time.time(); stale=0
    print(f"[PTQ {args.variant}] {100*ptq['accuracy']:.4f}% scales={json.dumps(scales)}",flush=True)
    for epoch in range(1,args.epochs+1):
        student.train()
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True); logits=strict_forward(student,x,scales)
            with torch.no_grad(): teacher_logits=teacher(x)
            loss=criterion(logits,y)+0.12*F.smooth_l1_loss(logits,teacher_logits); loss.backward(); optimizer.step()
        scheduler.step(); row=evaluate(student,val_loader,scales)
        print(f"[QAT {args.variant} {epoch:02d}] acc={100*row['accuracy']:.4f}% sens={100*row['sensitivity']:.2f}% th={row['threshold']:.3f}",flush=True)
        if (row["accuracy"],row["macro_f1"])>(best["accuracy"],best["macro_f1"]): best=row; best_epoch=epoch; best_state=copy.deepcopy(student.state_dict()); stale=0
        else: stale+=1
        if epoch>=16 and stale>=10: break
    out=args.output or root/f"wecg_grid_strict_qat_20260720/{args.variant}"; out.mkdir(parents=True,exist_ok=True)
    result={"format":"ecg_wecg_grid_strict_qat_v1","variant":args.variant,"source_checkpoint":str(source_path),"widths":list(widths),"fc_width":fc_width,"last_dilation":dilation,"parameters":sum(p.numel() for p in student.parameters()),"activation_scales":scales,"ptq_metrics":ptq,"best_epoch":best_epoch,"best_metrics":best,"elapsed_seconds":time.time()-started}
    torch.save({"model":best_state,**result},out/"best.pt"); (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0


if __name__=="__main__": raise SystemExit(main())
