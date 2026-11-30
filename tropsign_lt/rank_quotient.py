"""Train-only effective-rank and channel-quotient diagnostics.

The helpers in this module are descriptive.  They do not change the deployed
network and deliberately avoid treating a low effective rank as an automatic
license to prune.  Width decisions must still pass strict-QAT and native gates.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor


def spectral_summary(matrix: Tensor, *, relative_tolerance: float = 1e-3) -> dict:
    """Return entropy/stable/numerical ranks for a two-dimensional matrix."""

    if matrix.ndim != 2:
        raise ValueError("spectral input must be two-dimensional")
    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError("relative tolerance must lie in (0,1)")
    working = matrix.detach().to(torch.float64)
    # Activation audits have tens of thousands of rows but at most a few dozen
    # channels.  Diagonalising the small Gram matrix is exactly equivalent for
    # singular values and avoids a needlessly expensive tall-matrix SVD.
    if max(working.shape) <= 4096:
        values = torch.linalg.svdvals(working)
    else:
        if working.shape[0] >= working.shape[1]:
            gram = working.t().matmul(working)
        else:
            gram = working.matmul(working.t())
        eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        values = eigenvalues.sqrt().flip(0)
        # Forming X^T X squares the condition number. Values below this
        # round-off floor are not recoverable singular directions and would
        # otherwise inflate entropy rank for an exactly low-rank matrix.
        if values.numel() and float(values.max()) > 0.0:
            floor = (
                values.max()
                * math.sqrt(torch.finfo(values.dtype).eps)
                * min(working.shape)
            )
            values = values.masked_fill(values < floor, 0.0)
    if values.numel() == 0:
        raise ValueError("spectral input cannot be empty")
    total = values.sum()
    if float(total) <= 0.0:
        effective_rank = stable_rank = 0.0
        numerical_rank = 0
    else:
        probabilities = values / total
        entropy = -(probabilities * probabilities.clamp_min(1e-300).log()).sum()
        effective_rank = float(entropy.exp().item())
        stable_rank = float((values.square().sum() / values.max().square()).item())
        numerical_rank = int((values >= values.max() * relative_tolerance).sum().item())
    maximum_rank = min(matrix.shape)
    return {
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "maximum_rank": int(maximum_rank),
        "effective_rank": effective_rank,
        "effective_rank_fraction": effective_rank / max(maximum_rank, 1),
        "stable_rank": stable_rank,
        "stable_rank_fraction": stable_rank / max(maximum_rank, 1),
        "numerical_rank": numerical_rank,
        "relative_tolerance": float(relative_tolerance),
        "singular_values": [float(value) for value in values.cpu().tolist()],
    }


def channel_correlation(observations: Tensor, *, eps: float = 1e-10) -> Tensor:
    """Pearson correlation between activation channels.

    ``observations`` has shape ``[samples, channels]``. Constant channels are
    retained with zero off-diagonal correlation and unit diagonal.
    """

    if observations.ndim != 2 or observations.shape[0] < 2:
        raise ValueError("channel observations must be [samples>=2, channels]")
    centered = observations.detach().to(torch.float64)
    centered = centered - centered.mean(dim=0, keepdim=True)
    norms = centered.square().sum(dim=0).sqrt()
    normalized = centered / norms.clamp_min(eps)
    correlation = normalized.t().matmul(normalized).clamp(-1.0, 1.0)
    correlation.fill_diagonal_(1.0)
    return correlation


def representative_correlation_cover(
    correlation: Tensor, *, threshold: float
) -> tuple[tuple[int, ...], ...]:
    """Greedily cover channels by positive-correlation representative stars."""

    if correlation.ndim != 2 or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("correlation must be a square matrix")
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("correlation threshold must lie in [-1,1]")
    remaining = set(range(correlation.shape[0]))
    clusters: list[tuple[int, ...]] = []
    while remaining:
        ordered = sorted(remaining)
        representative = max(
            ordered,
            key=lambda index: (
                sum(
                    float(correlation[index, other]) >= threshold
                    for other in remaining
                ),
                -index,
            ),
        )
        cluster = tuple(
            other
            for other in ordered
            if float(correlation[representative, other]) >= threshold
        )
        if not cluster:
            cluster = (representative,)
        clusters.append(cluster)
        remaining.difference_update(cluster)
    return tuple(clusters)


def correlation_graph_summary(
    observations: Tensor, *, thresholds: Sequence[float] = (0.9, 0.95, 0.98)
) -> dict:
    correlation = channel_correlation(observations)
    channels = correlation.shape[0]
    mask = ~torch.eye(channels, dtype=torch.bool, device=correlation.device)
    off_diagonal = correlation[mask]
    maximum_peer = correlation.masked_fill(
        torch.eye(channels, dtype=torch.bool, device=correlation.device), -1.0
    ).max(dim=1).values
    covers = {}
    for threshold in thresholds:
        clusters = representative_correlation_cover(correlation, threshold=threshold)
        covers[str(threshold)] = {
            "representatives": len(clusters),
            "reduction_fraction": 1.0 - len(clusters) / channels,
            "cluster_sizes": [len(cluster) for cluster in clusters],
            "clusters": [list(cluster) for cluster in clusters],
        }
    return {
        "channels": int(channels),
        "mean_off_diagonal_correlation": float(off_diagonal.mean().item()),
        "mean_absolute_off_diagonal_correlation": float(off_diagonal.abs().mean().item()),
        "mean_maximum_positive_peer_correlation": float(maximum_peer.mean().item()),
        "maximum_positive_peer_correlation": float(maximum_peer.max().item()),
        "positive_edge_fraction": {
            str(threshold): float((off_diagonal >= threshold).to(torch.float64).mean().item())
            for threshold in thresholds
        },
        "representative_covers": covers,
    }


def tile_aligned_rank_widths(
    effective_rank: float,
    source_width: int,
    *,
    tile: int = 8,
    safety_factors: Sequence[float] = (1.25, 1.5, 2.0),
) -> dict[str, int]:
    if effective_rank < 0.0 or source_width <= 0 or tile <= 0:
        raise ValueError("rank, source width and tile must be valid")
    result = {}
    for factor in safety_factors:
        if factor <= 0.0:
            raise ValueError("rank safety factors must be positive")
        raw = max(1, math.ceil(effective_rank * factor))
        aligned = min(source_width, int(math.ceil(raw / tile) * tile))
        result[str(factor)] = aligned
    return result
