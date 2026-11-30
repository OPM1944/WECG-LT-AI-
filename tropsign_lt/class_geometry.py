"""Training-only class-confusion graph and classifier geometry losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def confusion_adjacency(
    probability_sums: Tensor,
    class_counts: Tensor,
    *,
    neighbors: int = 3,
    eps: float = 1e-12,
) -> Tensor:
    """Build a symmetric row-normalized class graph from train-only soft errors."""

    if probability_sums.ndim != 2 or probability_sums.shape[0] != probability_sums.shape[1]:
        raise ValueError("probability sums must be a square class matrix")
    classes = probability_sums.shape[0]
    if class_counts.shape != (classes,):
        raise ValueError("class counts differ from probability matrix")
    if neighbors <= 0 or neighbors >= classes:
        raise ValueError("neighbors must lie in [1, classes-1]")
    conditional = probability_sums.to(torch.float64) / class_counts.to(
        torch.float64
    ).clamp_min(1.0).reshape(-1, 1)
    conditional.fill_diagonal_(0.0)
    symmetric = 0.5 * (conditional + conditional.t())
    top = torch.topk(symmetric, k=neighbors, dim=1).indices
    mask = torch.zeros_like(symmetric, dtype=torch.bool)
    mask.scatter_(1, top, True)
    mask = mask | mask.t()
    adjacency = symmetric * mask
    adjacency.fill_diagonal_(0.0)
    adjacency = adjacency / adjacency.sum(dim=1, keepdim=True).clamp_min(eps)
    return adjacency.to(torch.float32)


def confusion_margin_loss(
    logits: Tensor,
    labels: Tensor,
    adjacency: Tensor,
    *,
    margin: float = 1.0,
) -> Tensor:
    """Penalize insufficient true-vs-confusing-class logit margins."""

    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError("logits/labels have incompatible shapes")
    if adjacency.shape != (logits.shape[1], logits.shape[1]):
        raise ValueError("adjacency differs from classifier width")
    if margin <= 0.0:
        raise ValueError("margin must be positive")
    weights = adjacency.to(device=logits.device, dtype=logits.dtype)[labels]
    true_logits = logits.gather(1, labels.reshape(-1, 1))
    penalties = F.relu(margin - (true_logits - logits)).square()
    per_sample = (weights * penalties).sum(dim=1) / weights.sum(dim=1).clamp_min(
        torch.finfo(logits.dtype).eps
    )
    return per_sample.mean()


def simplex_classifier_loss(weight: Tensor) -> Tensor:
    """Pull normalized classifier rows toward a centered simplex Gram matrix."""

    if weight.ndim != 2 or weight.shape[0] < 2:
        raise ValueError("classifier weight must be [classes>=2, features]")
    normalized = F.normalize(weight, dim=1)
    gram = normalized @ normalized.t()
    classes = weight.shape[0]
    target = torch.full_like(gram, -1.0 / float(classes - 1))
    target.fill_diagonal_(1.0)
    return (gram - target).square().mean()
