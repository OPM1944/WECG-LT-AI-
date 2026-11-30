"""Head-only stochastic-probit primitives for attribution-safe LTsim audits.

This module deliberately separates three claims:

* a compiled optical trunk can be evaluated once;
* a small optical head can be sampled repeatedly on the same pooled feature;
* thresholded native LTsim outputs may provide useful Bernoulli observations.

The final point is an empirical question.  The helpers below expose the
measurements needed to answer it; they do not label LTsim's current float
output interface as a physical one-bit ADC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from .compiled_ltsim import CompiledLTSimModel
from .ltsim_layers import LTSimMVMRunner, MVMCache


@dataclass(frozen=True)
class DifferentialHeadSpec:
    """Shape contract for ``[+W replicas, -W replicas]`` physical outputs."""

    input_dim: int = 192
    latent_dim: int = 16
    replicas: int = 2

    def validate(self) -> None:
        if self.input_dim <= 0 or self.latent_dim <= 0 or self.replicas <= 0:
            raise ValueError("differential-head dimensions must be positive")

    @property
    def physical_outputs(self) -> int:
        return 2 * self.replicas * self.latent_dim

    @property
    def unique_parameters(self) -> int:
        return self.input_dim * self.latent_dim + self.latent_dim

    @property
    def physical_macs(self) -> int:
        return self.input_dim * self.physical_outputs


class DifferentialStochasticHead(nn.Module):
    """A tied latent projection materialized as positive/negative replicas.

    Only ``input_dim * latent_dim + latent_dim`` values are trainable.  The
    compiled LTsim matrix has ``2 * replicas * latent_dim`` output columns,
    ordered as all positive replicas followed by all negative replicas.
    """

    def __init__(self, spec: DifferentialHeadSpec = DifferentialHeadSpec()) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.projection = nn.Linear(spec.input_dim, spec.latent_dim)

    def latent_margins(self, pooled: Tensor) -> Tensor:
        if pooled.ndim != 2 or pooled.shape[1] != self.spec.input_dim:
            raise ValueError(f"pooled feature must have shape [batch,{self.spec.input_dim}]")
        return self.projection(pooled)

    def forward(self, pooled: Tensor) -> Tensor:
        margins = self.latent_margins(pooled)
        positive = torch.cat([margins] * self.spec.replicas, dim=-1)
        negative = torch.cat([-margins] * self.spec.replicas, dim=-1)
        return torch.cat((positive, negative), dim=-1)

    def materialized_weight_in_out(self) -> Tensor:
        base = self.projection.weight.t()
        positive = torch.cat([base] * self.spec.replicas, dim=1)
        negative = torch.cat([-base] * self.spec.replicas, dim=1)
        return torch.cat((positive, negative), dim=1)

    def materialized_bias(self) -> Tensor:
        base = self.projection.bias
        if base is None:
            raise RuntimeError("differential stochastic head requires a bias")
        positive = torch.cat([base] * self.spec.replicas, dim=0)
        negative = torch.cat([-base] * self.spec.replicas, dim=0)
        return torch.cat((positive, negative), dim=0)


class CompiledDifferentialStochasticHead:
    """Materialize a tied differential head once and run it through LTsim."""

    def __init__(
        self,
        head: DifferentialStochasticHead,
        runner: LTSimMVMRunner,
        *,
        activation_scale: float | None = None,
        pad_to_native_tile: bool = False,
    ) -> None:
        self.head = head.eval()
        self.spec = head.spec
        self.runner = runner
        self.activation_scale = activation_scale
        self.cache: MVMCache = runner.build_cache(
            head.materialized_weight_in_out().detach(),
            head.materialized_bias().detach(),
            fold_bias=True,
            pad_input_to_multiple=8 if pad_to_native_tile else None,
            pad_output_to_multiple=2 if pad_to_native_tile else None,
        )

    @torch.no_grad()
    def __call__(self, pooled: Tensor) -> Tensor:
        if pooled.ndim != 2 or pooled.shape[1] != self.spec.input_dim:
            raise ValueError(f"pooled feature must have shape [batch,{self.spec.input_dim}]")
        return self.runner.linear_cached(
            pooled,
            self.cache,
            activation_scale=self.activation_scale,
        )


def split_physical_replicas(values: Tensor, spec: DifferentialHeadSpec) -> tuple[Tensor, Tensor]:
    """Return positive and negative groups with shape ``[..., replicas, latent]``."""

    spec.validate()
    if values.shape[-1] != spec.physical_outputs:
        raise ValueError(f"physical values must end in width {spec.physical_outputs}")
    group_width = spec.replicas * spec.latent_dim
    leading = values.shape[:-1]
    positive = values[..., :group_width].reshape(*leading, spec.replicas, spec.latent_dim)
    negative = values[..., group_width:].reshape(*leading, spec.replicas, spec.latent_dim)
    return positive, negative


def differential_observations(bits: Tensor, spec: DifferentialHeadSpec) -> Tensor:
    """Convert physical threshold bits into signed replica observations."""

    positive, negative = split_physical_replicas(bits.to(torch.float32), spec)
    return positive - negative


@dataclass(frozen=True)
class HeadOnlyShotTrace:
    pooled: Tensor
    logits: Tensor


@torch.no_grad()
def collect_head_only_shots(
    model: CompiledLTSimModel,
    images: Tensor,
    *,
    shots: int,
) -> HeadOnlyShotTrace:
    """Run four trunk MVMs once, then only the head MVM ``shots`` times."""

    if shots <= 0:
        raise ValueError("shots must be positive")
    pooled = model.forward_trunk(images)
    logits = torch.stack([model.forward_head(pooled) for _ in range(shots)], dim=0)
    return HeadOnlyShotTrace(pooled=pooled, logits=logits)


@torch.no_grad()
def collect_full_network_shots(
    model: CompiledLTSimModel,
    images: Tensor,
    *,
    shots: int,
) -> Tensor:
    """Retain the historical full-network repeated-shot baseline."""

    if shots <= 0:
        raise ValueError("shots must be positive")
    return torch.stack([model(images) for _ in range(shots)], dim=0)


def threshold_logits(logits: Tensor, thresholds: Tensor) -> Tensor:
    if logits.shape[-1] != thresholds.numel():
        raise ValueError("threshold width must match the final logit dimension")
    return logits > thresholds.to(device=logits.device, dtype=logits.dtype)


def noise_residual_correlation(logits: Tensor, *, epsilon: float = 1e-12) -> Tensor:
    """Estimate channel correlation after removing each sample's shot mean.

    ``logits`` must be ``[shots, samples, channels]``.  Removing the per-sample
    mean prevents ordinary between-image feature variation from being mistaken
    for correlated LTsim randomness.
    """

    if logits.ndim != 3 or logits.shape[0] < 2:
        raise ValueError("logits must have shape [shots>=2,samples,channels]")
    residual = logits.to(torch.float64) - logits.to(torch.float64).mean(dim=0, keepdim=True)
    flat = residual.reshape(-1, residual.shape[-1])
    flat = flat - flat.mean(dim=0, keepdim=True)
    covariance = flat.t().matmul(flat) / float(max(1, flat.shape[0] - 1))
    std = covariance.diag().clamp_min(0.0).sqrt()
    denominator = std[:, None] * std[None, :]
    correlation = torch.where(
        denominator > epsilon,
        covariance / denominator.clamp_min(epsilon),
        torch.zeros_like(covariance),
    )
    variable = std > epsilon
    diagonal = torch.arange(correlation.shape[0], device=correlation.device)
    correlation[diagonal, diagonal] = variable.to(correlation.dtype)
    return correlation.to(torch.float32)


def mean_absolute_offdiagonal(correlation: Tensor) -> float:
    if correlation.ndim != 2 or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("correlation must be square")
    if correlation.shape[0] < 2:
        return 0.0
    mask = ~torch.eye(correlation.shape[0], dtype=torch.bool, device=correlation.device)
    return float(correlation[mask].abs().mean().item())


def effective_noise_rank(logits: Tensor, *, epsilon: float = 1e-12) -> float:
    """Participation-ratio rank of shot residual covariance."""

    if logits.ndim != 3 or logits.shape[0] < 2:
        raise ValueError("logits must have shape [shots>=2,samples,channels]")
    residual = logits.to(torch.float64) - logits.to(torch.float64).mean(dim=0, keepdim=True)
    flat = residual.reshape(-1, residual.shape[-1])
    covariance = flat.t().matmul(flat) / float(max(1, flat.shape[0] - 1))
    total = covariance.diag().sum()
    if float(total.item()) <= epsilon:
        return 0.0
    # For a symmetric covariance matrix, sum(lambda_i^2) equals the squared
    # Frobenius norm.  This avoids LAPACK/SVD, which is absent from the minimal
    # ROCm host and competition-container PyTorch builds used by this project.
    return float((total.square() / covariance.square().sum().clamp_min(epsilon)).item())


def greedy_low_correlation_pairs(correlation: Tensor, pairs: int) -> list[tuple[int, int]]:
    """Choose disjoint channel pairs with the smallest absolute correlation."""

    if correlation.ndim != 2 or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("correlation must be square")
    if pairs < 0 or 2 * pairs > correlation.shape[0]:
        raise ValueError("requested pair count does not fit the channel count")
    candidates = sorted(
        (
            (float(abs(correlation[i, j].item())), i, j)
            for i in range(correlation.shape[0])
            for j in range(i + 1, correlation.shape[0])
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    selected: list[tuple[int, int]] = []
    used: set[int] = set()
    for _, first, second in candidates:
        if first in used or second in used:
            continue
        selected.append((first, second))
        used.update((first, second))
        if len(selected) == pairs:
            return selected
    raise RuntimeError("unable to construct the requested disjoint channel pairs")


def _average_ranks(values: Tensor) -> Tensor:
    values = values.detach().to(torch.float64).reshape(-1)
    order = torch.argsort(values, stable=True)
    ranks = torch.empty_like(values)
    position = 0
    while position < order.numel():
        end = position + 1
        current = values[order[position]]
        while end < order.numel() and bool(values[order[end]] == current):
            end += 1
        average = 0.5 * float(position + end - 1)
        ranks[order[position:end]] = average
        position = end
    return ranks


def _spearman(first: Tensor, second: Tensor, *, epsilon: float = 1e-12) -> float:
    if first.numel() != second.numel() or first.numel() < 2:
        return 0.0
    x = _average_ranks(first)
    y = _average_ranks(second)
    x = x - x.mean()
    y = y - y.mean()
    denominator = x.square().sum().sqrt() * y.square().sum().sqrt()
    if float(denominator.item()) <= epsilon:
        return 0.0
    return float((x * y).sum().div(denominator).item())


def probability_margin_metrics(
    reference_logits: Tensor,
    noisy_logits: Tensor,
    thresholds: Tensor,
    *,
    saturation_epsilon: float = 0.05,
) -> list[dict[str, float | int | bool]]:
    """Measure whether native firing probability tracks a fixed-head margin.

    The reference is a noise-off head evaluation on the exact pooled features.
    This function does not fit thresholds or alter margins, so a non-saturated
    fraction cannot be manufactured by a post-hoc comparator sweep.
    """

    if reference_logits.ndim != 2 or noisy_logits.ndim != 3:
        raise ValueError("reference/noisy logits must be [samples,channels] and [shots,samples,channels]")
    if tuple(noisy_logits.shape[1:]) != tuple(reference_logits.shape):
        raise ValueError("reference and noisy logits must describe the same samples/channels")
    if thresholds.numel() != reference_logits.shape[1]:
        raise ValueError("threshold width must match channel count")
    threshold_view = thresholds.to(reference_logits).reshape(1, -1)
    margins = reference_logits - threshold_view
    probabilities = (noisy_logits > threshold_view.reshape(1, 1, -1)).to(torch.float32).mean(dim=0)
    metrics: list[dict[str, float | int | bool]] = []
    for channel in range(reference_logits.shape[1]):
        probability = probabilities[:, channel]
        margin = margins[:, channel]
        nonsaturated = (probability > saturation_epsilon) & (probability < 1.0 - saturation_epsilon)
        metrics.append(
            {
                "channel": channel,
                "spearman_margin_probability": _spearman(margin, probability),
                "non_saturated_fraction": float(nonsaturated.to(torch.float32).mean().item()),
                "non_saturated_samples": int(nonsaturated.sum().item()),
                "probability_min": float(probability.min().item()),
                "probability_max": float(probability.max().item()),
                # A deterministic hard step may vary from zero to one across
                # images without exposing any stochastic probability level.
                # Require at least one empirical firing rate strictly inside
                # the saturation bounds before calling the channel useful for
                # a probability-readout experiment.
                "probability_changes": bool(nonsaturated.any()),
            }
        )
    return metrics


def summarize_probability_margin_metrics(
    metrics: Sequence[dict[str, float | int | bool]],
    *,
    monotonic_spearman: float = 0.5,
) -> dict[str, float | int]:
    if not metrics:
        raise ValueError("at least one channel metric is required")
    monotonic = [float(item["spearman_margin_probability"]) >= monotonic_spearman for item in metrics]
    changing = [bool(item["probability_changes"]) for item in metrics]
    nonsaturated = torch.tensor(
        [float(item["non_saturated_fraction"]) for item in metrics], dtype=torch.float32
    )
    return {
        "channels": len(metrics),
        "monotonic_channels": sum(monotonic),
        "monotonic_fraction": sum(monotonic) / len(metrics),
        "probability_changing_channels": sum(changing),
        "probability_changing_fraction": sum(changing) / len(metrics),
        "mean_non_saturated_fraction": float(nonsaturated.mean().item()),
        "median_non_saturated_fraction": float(nonsaturated.median().item()),
    }
