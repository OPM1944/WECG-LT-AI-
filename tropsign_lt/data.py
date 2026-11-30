from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset


@dataclass(frozen=True)
class GTSRBLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader


def build_gtsrb_loaders(
    data_root: str | Path,
    *,
    test_data_root: str | Path | None = None,
    batch_size: int = 128,
    image_size: int = 32,
    val_fraction: float = 0.1,
    seed: int = 0,
    num_workers: int = 2,
    download: bool = False,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
    grayscale: bool = False,
) -> GTSRBLoaders:
    """Build GTSRB loaders with `[0,1]` tensor inputs for strict LTsim."""

    try:
        from torchvision import datasets, transforms
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("GTSRB loading requires torchvision") from exc

    common = [transforms.Resize((image_size, image_size))]
    if grayscale:
        common.append(transforms.Grayscale(num_output_channels=1))
    train_tf = transforms.Compose(
        common
        + [
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
        ]
    )
    eval_tf = transforms.Compose(common + [transforms.ToTensor()])
    root = Path(data_root)
    train_full_dir = root / "GTSRB" / "Final_Training" / "Images"
    if train_full_dir.is_dir():
        train_full = datasets.ImageFolder(str(train_full_dir), transform=train_tf, is_valid_file=lambda p: p.lower().endswith(".ppm"))
        val_full = datasets.ImageFolder(str(train_full_dir), transform=eval_tf, is_valid_file=lambda p: p.lower().endswith(".ppm"))
    else:
        train_full = datasets.GTSRB(root=str(root), split="train", transform=train_tf, download=download)
        val_full = datasets.GTSRB(root=str(root), split="train", transform=eval_tf, download=False)
    train_eval_labels = _collect_labels(train_full)
    train_idx, val_idx = _stratified_split(train_eval_labels, val_fraction=val_fraction, seed=seed)
    train_idx = _limit_indices(train_idx, train_limit, seed=seed + 101)
    val_idx = _limit_indices(val_idx, val_limit, seed=seed + 102)
    test_root = Path(test_data_root) if test_data_root is not None else root
    test_set = datasets.GTSRB(root=str(test_root), split="test", transform=eval_tf, download=download)
    if test_limit is not None:
        test_set = Subset(test_set, _limit_indices(list(range(len(test_set))), test_limit, seed=seed + 103))
    return GTSRBLoaders(
        train=DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True, num_workers=num_workers),
        val=DataLoader(Subset(val_full, val_idx), batch_size=batch_size, shuffle=False, num_workers=num_workers),
        test=DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )


def _collect_labels(dataset: Any) -> list[int]:
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        return [int(label) for label in targets]
    samples = getattr(dataset, "_samples", None)
    if samples is not None:
        return [int(label) for _, label in samples]
    labels: list[int] = []
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        labels.append(int(label))
    return labels


def _stratified_split(labels: list[int], *, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(idx)
    gen = torch.Generator().manual_seed(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for indices in by_class.values():
        order = torch.randperm(len(indices), generator=gen).tolist()
        shuffled = [indices[i] for i in order]
        n_val = max(1, int(round(len(shuffled) * val_fraction)))
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])
    return sorted(train_idx), sorted(val_idx)


def _limit_indices(indices: list[int], limit: int | None, *, seed: int) -> list[int]:
    if limit is None or limit >= len(indices):
        return list(indices)
    if limit <= 0:
        raise ValueError("limit must be positive")
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(indices), generator=gen)[:limit].tolist()
    return sorted(indices[i] for i in order)
