"""Fixed-scale folded-BN strict QAT for :mod:`tropsign_lt.rhythm_tail`."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from .electric_noise import TorchLTSimNoiseConfig, TorchLTSimNoiseLike
from .qat import fold_conv_bn_differentiable, quantized_conv2d_ste, quantized_linear_ste
from .rhythm_tail import RhythmTail


def required_rhythm_scale_names(model: RhythmTail) -> set[str]:
    return {*(f"conv{index}" for index in range(1, model.num_conv_layers + 1)), "head"}


def forward_rhythm_tail_strict_qat(
    model: RhythmTail,
    x: Tensor,
    *,
    activation_scales: Mapping[str, float],
    input_bits: int,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_by_layer: Mapping[str, TorchLTSimNoiseLike | None] | None = None,
    noise_training: bool = True,
) -> Tensor:
    scales = dict(activation_scales)
    missing = sorted(required_rhythm_scale_names(model).difference(scales))
    if missing:
        raise ValueError(f"missing fixed activation scales: {missing}")
    if noise_config is not None and noise_by_layer is not None:
        raise ValueError("provide either noise_config or noise_by_layer, not both")
    model._validate_input(x)
    x = model._temporal_unshuffle(x)

    def noise_for(name: str) -> TorchLTSimNoiseLike | None:
        return noise_config if noise_by_layer is None else noise_by_layer.get(name)

    activations: list[Tensor] = []
    for index in range(1, model.num_conv_layers + 1):
        weight, bias, stride, padding, dilation = fold_conv_bn_differentiable(model, index)
        x = quantized_conv2d_ste(
            x,
            weight,
            bias,
            stride,
            padding,
            dilation,
            input_bits=input_bits,
            fixed_activation_scale=scales[f"conv{index}"],
            noise_config=noise_for(f"conv{index}"),
            noise_training=noise_training,
        )
        x = model.relu(x)
        x = model._post_conv(x, index - 1)
        activations.append(x)
    features = model._aggregate(activations)
    return quantized_linear_ste(
        features,
        model.head.weight,
        model.head.bias,
        input_bits=input_bits,
        fixed_activation_scale=scales["head"],
        noise_config=noise_for("head"),
        noise_training=noise_training,
    )


@torch.no_grad()
def collect_rhythm_activation_scales(
    model: RhythmTail,
    batches: Iterable[Any],
    *,
    device: torch.device,
    input_bits: int,
    quantile: float = 0.999,
    max_batches: int = 32,
    max_values_per_layer: int = 200_000,
) -> dict[str, float]:
    if input_bits not in (2, 4, 8):
        raise ValueError("input_bits must be 2, 4, or 8")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must lie in (0,1]")
    names = [f"conv{index}" for index in range(1, model.num_conv_layers + 1)] + ["head"]
    values: dict[str, list[Tensor]] = {name: [] for name in names}

    def retain(name: str, activation: Tensor) -> None:
        flat = activation.detach().to(torch.float32).reshape(-1).cpu()
        if flat.numel() > max_values_per_layer:
            positions = torch.linspace(0, flat.numel() - 1, max_values_per_layer).round().long()
            flat = flat[positions]
        values[name].append(flat)

    was_training = model.training
    model.eval()
    for batch_index, batch in enumerate(batches):
        if batch_index >= max_batches:
            break
        x, _ = unpack_rhythm_batch(batch)
        x = x.to(device, non_blocking=True)
        model._validate_input(x)
        x = model._temporal_unshuffle(x)
        activations: list[Tensor] = []
        for index in range(1, model.num_conv_layers + 1):
            retain(f"conv{index}", x)
            x = model.relu(getattr(model, f"bn{index}")(getattr(model, f"conv{index}")(x)))
            x = model._post_conv(x, index - 1)
            activations.append(x)
        features = model._aggregate(activations)
        retain("head", features)
    model.train(was_training)

    qmax = float((1 << input_bits) - 1)
    scales: dict[str, float] = {}
    for name, chunks in values.items():
        if not chunks:
            raise ValueError(f"no calibration values collected for {name}")
        merged = torch.cat(chunks)
        if merged.numel() > max_values_per_layer:
            positions = torch.linspace(0, merged.numel() - 1, max_values_per_layer).round().long()
            merged = merged[positions]
        maximum = float(torch.quantile(merged, quantile).item())
        scales[name] = max(maximum, 1e-6) / qmax
    return scales


@torch.no_grad()
def evaluate_rhythm_model(
    model: RhythmTail,
    loader,
    *,
    device: torch.device,
    amp: bool,
    activation_scales: Mapping[str, float] | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_by_layer: Mapping[str, TorchLTSimNoiseLike | None] | None = None,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    if not 0.0 <= decision_threshold <= 1.0:
        raise ValueError("decision_threshold must lie in [0,1]")
    model.eval()
    targets: list[Tensor] = []
    scores: list[Tensor] = []
    predictions: list[Tensor] = []
    afl_only: list[Tensor] = []
    loss_sum = 0.0
    total = 0
    for batch in loader:
        x, y = unpack_rhythm_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            if activation_scales is None:
                logits = model(x)
            else:
                logits = forward_rhythm_tail_strict_qat(
                    model,
                    x,
                    activation_scales=activation_scales,
                    input_bits=input_bits,
                    noise_config=noise_config,
                    noise_by_layer=noise_by_layer,
                    noise_training=False,
                )
            loss = rhythm_classification_loss(logits, y)
        probability = rhythm_positive_probability(logits.float())
        prediction = (probability >= decision_threshold).to(torch.long)
        count = int(y.numel())
        loss_sum += float(loss.item()) * count
        total += count
        targets.append(y.cpu())
        scores.append(probability.cpu())
        predictions.append(prediction.cpu())
        if isinstance(batch, Mapping) and "afl_only" in batch:
            afl_only.append(torch.as_tensor(batch["afl_only"]).bool().cpu())
    target = torch.cat(targets)
    score = torch.cat(scores)
    prediction = torch.cat(predictions)
    metrics = binary_classification_metrics(target, prediction, score)
    metrics["decision_threshold"] = float(decision_threshold)
    metrics["loss"] = loss_sum / max(total, 1)
    metrics["samples"] = total
    if afl_only:
        mask = torch.cat(afl_only)
        metrics["afl_only_samples"] = int(mask.sum().item())
        metrics["afl_only_false_positive_rate"] = (
            float(prediction[mask].float().mean().item()) if torch.any(mask) else None
        )
    return metrics


def rhythm_positive_probability(logits: Tensor) -> Tensor:
    """Return AFIB probability for either one-logit or legacy two-logit heads."""

    if logits.ndim != 2:
        raise ValueError(f"expected [batch, outputs] logits, got {tuple(logits.shape)}")
    if logits.shape[1] == 1:
        return torch.sigmoid(logits[:, 0])
    if logits.shape[1] == 2:
        return logits.softmax(dim=1)[:, 1]
    raise ValueError(f"binary rhythm model must have one or two outputs, got {logits.shape[1]}")


def rhythm_classification_loss(
    logits: Tensor,
    target: Tensor,
    *,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Binary loss matching the physical head without an electronic matrix."""

    if logits.ndim != 2:
        raise ValueError(f"expected [batch, outputs] logits, got {tuple(logits.shape)}")
    if logits.shape[1] == 1:
        smoothed = target.to(logits.dtype)
        if label_smoothing:
            smoothed = smoothed * (1.0 - label_smoothing) + 0.5 * label_smoothing
        return F.binary_cross_entropy_with_logits(logits[:, 0], smoothed)
    if logits.shape[1] == 2:
        return F.cross_entropy(logits, target, label_smoothing=label_smoothing)
    raise ValueError(f"binary rhythm model must have one or two outputs, got {logits.shape[1]}")


def rhythm_prediction(logits: Tensor, *, threshold: float = 0.5) -> Tensor:
    return (rhythm_positive_probability(logits) >= float(threshold)).to(torch.long)


def rhythm_logit_margin(logits: Tensor) -> Tensor:
    """Convert one- or two-output heads to the same AFIB-vs-non-AF margin."""

    if logits.ndim != 2:
        raise ValueError(f"expected [batch, outputs] logits, got {tuple(logits.shape)}")
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    raise ValueError(f"binary rhythm model must have one or two outputs, got {logits.shape[1]}")


def binary_classification_metrics(
    target: Tensor,
    prediction: Tensor,
    score: Tensor,
) -> dict[str, float | int]:
    target = target.to(torch.long).reshape(-1)
    prediction = prediction.to(torch.long).reshape(-1)
    score = score.to(torch.float32).reshape(-1)
    tp = int(torch.sum((target == 1) & (prediction == 1)).item())
    tn = int(torch.sum((target == 0) & (prediction == 0)).item())
    fp = int(torch.sum((target == 0) & (prediction == 1)).item())
    fn = int(torch.sum((target == 1) & (prediction == 0)).item())
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision_pos = tp / max(tp + fp, 1)
    precision_neg = tn / max(tn + fn, 1)
    f1_pos = 2 * precision_pos * sensitivity / max(precision_pos + sensitivity, 1e-12)
    f1_neg = 2 * precision_neg * specificity / max(precision_neg + specificity, 1e-12)
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "macro_f1": 0.5 * (f1_pos + f1_neg),
        "auroc": _binary_auroc(target, score),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def unpack_rhythm_batch(batch: Any) -> tuple[Tensor, Tensor]:
    if isinstance(batch, Mapping):
        return torch.as_tensor(batch["signal"]), torch.as_tensor(batch["target"])
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return torch.as_tensor(batch[0]), torch.as_tensor(batch[1])
    raise TypeError("rhythm batch must be a mapping or (signal, target) tuple")


def _binary_auroc(target: Tensor, score: Tensor) -> float:
    positives = int((target == 1).sum().item())
    negatives = int((target == 0).sum().item())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = torch.argsort(score, stable=True)
    sorted_score = score[order]
    ranks = torch.empty_like(score, dtype=torch.float64)
    start = 0
    while start < score.numel():
        end = start + 1
        while end < score.numel() and sorted_score[end] == sorted_score[start]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = float(ranks[target == 1].sum().item())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
