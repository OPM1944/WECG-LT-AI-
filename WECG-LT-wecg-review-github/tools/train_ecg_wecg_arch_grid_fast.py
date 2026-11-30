#!/usr/bin/env python3
"""Small, score-aware architecture grid over QRS/RR-organized ECG features."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from train_ecg_wecg_sw2_inspired_fast import metrics, read_ids  # noqa: E402


class WECGGridNet(nn.Module):
    def __init__(self, widths: tuple[int, ...], fc_width: int, last_dilation: int = 1) -> None:
        super().__init__(); layers: list[nn.Conv1d] = []
        inputs = (5, *widths[:-1]); kernels = (7, 5, *([3] * (len(widths) - 2)))
        for index, (cin, cout, kernel) in enumerate(zip(inputs, widths, kernels)):
            stride = 2 if index < 2 else 1
            dilation = last_dilation if index == len(widths) - 1 else 1
            layers.append(nn.Conv1d(cin, cout, kernel, stride=stride, padding=dilation * (kernel // 2), dilation=dilation))
        self.convs = nn.ModuleList(layers)
        self.fc = nn.Linear(2 * widths[-1], fc_width)
        self.out = nn.Linear(fc_width, 1)
        self.dropout = nn.Dropout(0.12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.convs:
            x = torch.relu(layer(x))
        x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.out(self.dropout(torch.relu(self.fc(x)))).squeeze(1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval(); ys = []; ps = []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu().numpy()); ys.append(y.numpy())
    return metrics(np.concatenate(ys).astype(np.int64), np.concatenate(ps))


def main() -> int:
    random.seed(20260720); np.random.seed(20260720); torch.manual_seed(20260720); torch.set_num_threads(8)
    feature_path = ROOT / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz"
    payload = np.load(feature_path); ids = [str(x) for x in payload["record_ids"]]; lookup = {x: i for i, x in enumerate(ids)}
    def make(path: Path) -> TensorDataset:
        ix = np.asarray([lookup[x] for x in read_ids(path)])
        return TensorDataset(torch.from_numpy(payload["values"][ix]).float(), torch.from_numpy(payload["targets"][ix]).float())
    train = make(ROOT / "outputs/rhythmtail_lt/splits/chapman_train.txt")
    validation = make(ROOT / "outputs/rhythmtail_lt/splits/chapman_validation.txt")
    train_loader = DataLoader(train, batch_size=256, shuffle=True)
    val_loader = DataLoader(validation, batch_size=512)
    labels = train.tensors[1].numpy(); positives = float(labels.sum())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = {
        "s3": ((12, 16, 20), 32, 1),
        "m3": ((16, 24, 32), 40, 1),
        "m3d2": ((16, 24, 32), 40, 2),
        "m4": ((16, 24, 32, 32), 40, 1),
        "l3": ((20, 32, 40), 48, 1),
    }
    root = ROOT / "outputs/rhythmtail_lt/wecg_arch_grid_20260720"; root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for name, (widths, fc_width, dilation) in variants.items():
        torch.manual_seed(20260720)
        model = WECGGridNet(widths, fc_width, dilation).to(device)
        params = sum(p.numel() for p in model.parameters())
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(math.sqrt((len(train)-positives)/positives), device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 42)
        best_acc = -1.0; best = {}; best_state = None; stale = 0; started = time.time()
        for epoch in range(1, 43):
            model.train()
            for x, y in train_loader:
                optimizer.zero_grad(set_to_none=True); loss = criterion(model(x.to(device)), y.to(device)); loss.backward(); optimizer.step()
            scheduler.step(); row = evaluate(model, val_loader, device)
            if row["accuracy"] > best_acc:
                best_acc = float(row["accuracy"]); best = {"epoch": epoch, "metrics": row}; best_state = copy.deepcopy(model.state_dict()); stale = 0
            else: stale += 1
            if epoch >= 20 and stale >= 10: break
        out = root / name; out.mkdir(exist_ok=True)
        record = {"variant": name, "widths": list(widths), "fc_width": fc_width, "last_dilation": dilation, "parameters": params, **best, "elapsed_seconds": time.time()-started}
        torch.save({"model": best_state, **record}, out / "best.pt")
        (out / "summary.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        summary[name] = record
        print(json.dumps(record, ensure_ascii=False), flush=True)
    ranking = sorted(summary, key=lambda x: (summary[x]["metrics"]["accuracy"], summary[x]["metrics"]["macro_f1"], -summary[x]["parameters"]), reverse=True)
    final = {"format": "ecg_wecg_arch_grid_v1", "device": str(device), "ranking": ranking, "variants": summary}
    (root / "summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"ranking": ranking, "best": summary[ranking[0]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
