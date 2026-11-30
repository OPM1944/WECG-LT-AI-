from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import OpticalCNNSpec, PooledOpticalCNNSpec


@dataclass(frozen=True)
class OpticalMACReport:
    optical_linear_macs: int
    electronic_linear_macs: int
    relu_ops: int
    argmax_ops: int

    @property
    def total_linear_macs(self) -> int:
        return self.optical_linear_macs + self.electronic_linear_macs

    @property
    def optical_linear_ratio(self) -> float:
        total = self.total_linear_macs
        return 0.0 if total == 0 else self.optical_linear_macs / total


def compute_optical_cnn_macs(spec: OpticalCNNSpec | None = None) -> OpticalMACReport:
    spec = spec or OpticalCNNSpec()
    c1, c2, c3 = spec.channels
    k1, k2, k3 = spec.kernels
    s = spec.stride
    h1 = spec.image_size // s
    h2 = h1 // s
    h3 = h2 // s
    conv1 = h1 * h1 * c1 * spec.in_channels * k1 * k1
    conv2 = h2 * h2 * c2 * c1 * k2 * k2
    conv3 = h3 * h3 * c3 * c2 * k3 * k3
    fc = (h3 * h3 * c3) * spec.num_classes
    relu_ops = h1 * h1 * c1 + h2 * h2 * c2 + h3 * h3 * c3
    argmax_ops = max(spec.num_classes - 1, 0)
    return OpticalMACReport(
        optical_linear_macs=int(conv1 + conv2 + conv3 + fc),
        electronic_linear_macs=0,
        relu_ops=int(relu_ops),
        argmax_ops=int(argmax_ops),
    )


def compute_pooled_optical_cnn_macs(spec: PooledOpticalCNNSpec | None = None) -> OpticalMACReport:
    spec = spec or PooledOpticalCNNSpec()
    c1, c2, c3 = spec.channels
    h0 = spec.image_size
    conv1 = h0 * h0 * c1 * spec.in_channels * 3 * 3
    h1 = h0 // 2
    if spec.early_pool:
        conv2 = h1 * h1 * c1 * c1 * 3 * 3
        conv3 = h1 * h1 * c2 * c1 * 3 * 3
        h2 = h1 // 2
        conv4 = h2 * h2 * c2 * c2 * 3 * 3
        conv5 = h2 * h2 * c3 * c2 * 3 * 3
        relu_ops = h0 * h0 * c1 + h1 * h1 * c1 + h1 * h1 * c2 + h2 * h2 * c2 + h2 * h2 * c3
    else:
        conv2 = h0 * h0 * c1 * c1 * 3 * 3
        conv3 = h1 * h1 * c2 * c1 * 3 * 3
        conv4 = h1 * h1 * c2 * c2 * 3 * 3
        h2 = h1 // 2
        conv5 = h2 * h2 * c3 * c2 * 3 * 3
        relu_ops = h0 * h0 * c1 * 2 + h1 * h1 * c2 * 2 + h2 * h2 * c3
    h3 = h2 // 2
    if spec.head_rank is None:
        fc = h3 * h3 * c3 * spec.num_classes
    else:
        fc = h3 * h3 * c3 * spec.head_rank + spec.head_rank * spec.num_classes
    argmax_ops = max(spec.num_classes - 1, 0)
    return OpticalMACReport(
        optical_linear_macs=int(conv1 + conv2 + conv3 + conv4 + conv5 + fc),
        electronic_linear_macs=0,
        relu_ops=int(relu_ops),
        argmax_ops=int(argmax_ops),
    )


def tropical_boundary_instability(mask_stack: torch.Tensor) -> torch.Tensor:
    """Mean `4 p(1-p)` over a boolean ReLU-mask stack with shots on dim 0."""

    if mask_stack.ndim < 2:
        raise ValueError("mask_stack must have shape (shots, ...)")
    p_open = mask_stack.to(torch.float32).mean(dim=0)
    return torch.mean(4.0 * p_open * (1.0 - p_open))


def sample_tropical_boundary_instability(mask_stack: torch.Tensor) -> torch.Tensor:
    """Per-sample TBI for mask stacks shaped `(shots, batch, ...)`."""

    if mask_stack.ndim < 3:
        raise ValueError("mask_stack must have shape (shots, batch, ...)")
    p_open = mask_stack.to(torch.float32).mean(dim=0)
    flat = (4.0 * p_open * (1.0 - p_open)).reshape(p_open.shape[0], -1)
    return flat.mean(dim=1)


def per_layer_tbi(mask_stack: torch.Tensor) -> torch.Tensor:
    """Tropical boundary instability for one layer.

    Expected shape is `(shots, batch, ...)`, returning one value per batch
    sample. A `(shots, ...)` tensor is also accepted and returns a scalar.
    """

    if mask_stack.ndim < 2:
        raise ValueError("mask_stack must have shape (shots, ...) or (shots, batch, ...)")
    p_open = mask_stack.to(torch.float32).mean(dim=0)
    instability = 4.0 * p_open * (1.0 - p_open)
    if mask_stack.ndim == 2:
        return instability.mean()
    if mask_stack.ndim >= 3:
        return instability.reshape(instability.shape[0], -1).mean(dim=1)
    return instability.mean()


def macro_tbi(mask_stacks: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Mean per-sample TBI across ReLU layers."""

    if not mask_stacks:
        return torch.empty(0)
    values = [per_layer_tbi(stack) for stack in mask_stacks]
    return torch.stack(values, dim=0).mean(dim=0)


def last_layer_tbi(mask_stacks: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Per-sample TBI from the last ReLU layer."""

    if not mask_stacks:
        return torch.empty(0)
    return per_layer_tbi(mask_stacks[-1])


def prediction_disagreement(per_shot_logits: torch.Tensor) -> torch.Tensor:
    """Fraction of shots not matching the modal predicted class per sample."""

    if per_shot_logits.ndim != 3:
        raise ValueError("per_shot_logits must have shape (shots, batch, classes)")
    preds = per_shot_logits.argmax(dim=-1)
    shots, batch = preds.shape
    if shots <= 1:
        return torch.zeros(batch, dtype=torch.float32, device=per_shot_logits.device)
    values = []
    for sample_idx in range(batch):
        counts = torch.bincount(preds[:, sample_idx].to(torch.int64), minlength=per_shot_logits.shape[-1])
        values.append(1.0 - counts.max().to(torch.float32) / float(shots))
    return torch.stack(values, dim=0)


def logit_variance(per_shot_logits: torch.Tensor) -> torch.Tensor:
    """Mean classwise logit variance across shots per sample."""

    if per_shot_logits.ndim != 3:
        raise ValueError("per_shot_logits must have shape (shots, batch, classes)")
    if per_shot_logits.shape[0] <= 1:
        return torch.zeros(per_shot_logits.shape[1], dtype=torch.float32, device=per_shot_logits.device)
    return per_shot_logits.to(torch.float32).var(dim=0, unbiased=False).mean(dim=1)


def entropy(mean_logits: torch.Tensor) -> torch.Tensor:
    """Softmax entropy per sample."""

    if mean_logits.ndim != 2:
        raise ValueError("mean_logits must have shape (batch, classes)")
    probs = torch.softmax(mean_logits, dim=1)
    return -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)


def top2_margin(mean_logits: torch.Tensor) -> torch.Tensor:
    """Top-1 minus top-2 softmax probability margin per sample."""

    if mean_logits.ndim != 2:
        raise ValueError("mean_logits must have shape (batch, classes)")
    probs = torch.softmax(mean_logits, dim=1)
    if probs.shape[1] < 2:
        return probs.squeeze(1)
    top2 = torch.topk(probs, k=2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def error_auroc_by_tbi(tbi_scores: torch.Tensor, errors: torch.Tensor) -> float:
    """AUROC for detecting errors using larger TBI as the risk score."""

    return binary_auroc(tbi_scores, errors.to(torch.int64))


def binary_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Rank-based AUROC without sklearn; labels are 1 for positive samples."""

    scores = scores.detach().flatten().to(torch.float64)
    labels = labels.detach().flatten().to(torch.int64)
    if scores.numel() != labels.numel():
        raise ValueError("scores and labels must have the same number of elements")
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum().item())
    n_neg = int(neg.sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(scores)
    sorted_scores = scores[order]
    ranks_sorted = torch.empty_like(sorted_scores)
    start = 0
    while start < sorted_scores.numel():
        end = start + 1
        while end < sorted_scores.numel() and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        ranks_sorted[start:end] = avg_rank
        start = end
    ranks = torch.empty_like(scores)
    ranks[order] = ranks_sorted
    rank_sum_pos = ranks[pos].sum()
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc.item())
