"""Training utilities for staged float -> folded-BN QAT NoiseCode-LT runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from .codebook import class_code_targets, soft_code_scores
from .electric_noise import TorchLTSimNoiseConfig
from .qat import forward_tile_strict_qat
from .tile_code_net import TileCodeNet, TileSoftmaxNet


@dataclass(frozen=True)
class CodeLoss:
    total: Tensor
    classification: Tensor
    bit_bce: Tensor


def noise_code_loss(
    code_logits: Tensor,
    labels: Tensor,
    codebook: Tensor,
    *,
    lambda_code: float = 1.0,
    decoder_temperature: float = 1.0,
) -> CodeLoss:
    if lambda_code < 0.0:
        raise ValueError("lambda_code must be nonnegative")
    if decoder_temperature <= 0.0:
        raise ValueError("decoder_temperature must be positive")
    targets = class_code_targets(labels, codebook).to(code_logits)
    probabilities = torch.sigmoid(code_logits)
    scores = soft_code_scores(probabilities, codebook.to(code_logits))
    classification = F.cross_entropy(scores / float(decoder_temperature), labels)
    bit_bce = F.binary_cross_entropy_with_logits(code_logits, targets)
    return CodeLoss(
        total=classification + float(lambda_code) * bit_bce,
        classification=classification,
        bit_bce=bit_bce,
    )


def forward_training_model(
    model: TileCodeNet | TileSoftmaxNet,
    x: Tensor,
    *,
    strict_qat: bool,
    input_bits: int,
    activation_scales: dict[str, float] | None = None,
    noise_config: TorchLTSimNoiseConfig | None = None,
) -> Tensor:
    if strict_qat:
        return forward_tile_strict_qat(
            model,
            x,
            activation_scales=activation_scales,
            input_bits=input_bits,
            noise_config=noise_config,
            noise_training=True,
        )
    return model(x)


def collect_fixed_activation_scales(
    model: TileCodeNet | TileSoftmaxNet,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    input_bits: int,
    quantile: float = 0.999,
    max_batches: int = 32,
    max_values_per_layer: int = 200_000,
) -> dict[str, float]:
    """Calibrate deterministic per-layer unsigned activation scales."""

    if input_bits not in (2, 4, 8):
        raise ValueError("input_bits must be 2, 4, or 8")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must lie in (0,1]")
    if max_batches <= 0 or max_values_per_layer <= 0:
        raise ValueError("calibration limits must be positive")
    values: dict[str, list[Tensor]] = {f"conv{index}": [] for index in range(1, 5)}
    values["head"] = []

    def retain(name: str, activation: Tensor) -> None:
        flat = activation.detach().to(torch.float32).reshape(-1).cpu()
        if flat.numel() > max_values_per_layer:
            positions = torch.linspace(0, flat.numel() - 1, max_values_per_layer).round().to(torch.long)
            flat = flat[positions]
        values[name].append(flat)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_index, (x, _) in enumerate(batches):
            if batch_index >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            for index in range(1, 5):
                retain(f"conv{index}", x)
                x = model.relu(getattr(model, f"bn{index}")(getattr(model, f"conv{index}")(x)))
            x = torch.flatten(model.pool(x), 1)
            retain("head", x)
    model.train(was_training)

    qmax = float((1 << input_bits) - 1)
    scales: dict[str, float] = {}
    for name, chunks in values.items():
        if not chunks:
            raise ValueError(f"no calibration values were collected for {name}")
        merged = torch.cat(chunks)
        # Sampling is bounded per batch; cap once more across the complete run.
        if merged.numel() > max_values_per_layer:
            positions = torch.linspace(0, merged.numel() - 1, max_values_per_layer).round().to(torch.long)
            merged = merged[positions]
        maximum = float(torch.quantile(merged, quantile).item())
        scales[name] = max(maximum, 1.0) / qmax
    return scales


@torch.no_grad()
def evaluate_tile_model(
    model: TileCodeNet | TileSoftmaxNet,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    codebook: Tensor | None,
    strict_qat: bool,
    input_bits: int,
    activation_scales: dict[str, float] | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, labels in loader:
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = (
            forward_tile_strict_qat(
                model,
                x,
                activation_scales=activation_scales,
                input_bits=input_bits,
                noise_config=None,
                noise_training=False,
            )
            if strict_qat
            else model(x)
        )
        if codebook is None:
            scores = logits
            loss = F.cross_entropy(scores, labels)
        else:
            scores = soft_code_scores(torch.sigmoid(logits), codebook.to(logits))
            loss = noise_code_loss(logits, labels, codebook.to(logits)).total
        total += int(labels.numel())
        correct += int((scores.argmax(dim=1) == labels).sum().item())
        loss_sum += float(loss.item()) * int(labels.numel())
    model.train(was_training)
    return {
        "loss": loss_sum / max(total, 1),
        "accuracy": correct / max(total, 1),
        "samples": float(total),
    }
