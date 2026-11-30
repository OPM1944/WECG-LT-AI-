"""Strict folded-BN QAT support for the PatchPyramid TT100K candidates."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from .accuracy_teacher import confusion_metrics
from .electric_noise import TorchLTSimNoiseConfig, TorchLTSimNoiseLike
from .patch_pyramid import PatchPyramid53K, PyramidTailR32, _PatchPyramidBase
from .qat import fold_conv_bn_differentiable, quantized_conv2d_ste, quantized_linear_ste
from .tiny_distill_training import resize_student_input


def _required_scale_names(model: _PatchPyramidBase) -> set[str]:
    return {*(f"conv{index}" for index in range(1, model.num_conv_layers + 1)), "head"}


def _strict_conv(
    model: _PatchPyramidBase,
    x: Tensor,
    index: int,
    *,
    scales: Mapping[str, float],
    input_bits: int,
    noise_config: TorchLTSimNoiseLike | None,
    noise_training: bool,
) -> Tensor:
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
        noise_config=noise_config,
        noise_training=noise_training,
    )
    return model.relu(x)


def forward_patch_pyramid_strict_qat(
    model: _PatchPyramidBase,
    x: Tensor,
    *,
    activation_scales: Mapping[str, float],
    input_bits: int,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_by_layer: Mapping[str, TorchLTSimNoiseLike | None] | None = None,
    noise_training: bool = True,
) -> Tensor:
    """Execute every learned Conv/Linear through the strict LTsim proxy."""

    scales = dict(activation_scales)
    missing = sorted(_required_scale_names(model).difference(scales))
    if missing:
        raise ValueError(f"missing fixed activation scales: {missing}")
    if noise_config is not None and noise_by_layer is not None:
        raise ValueError("provide either noise_config or noise_by_layer, not both")

    def noise_for(name: str) -> TorchLTSimNoiseLike | None:
        if noise_by_layer is None:
            return noise_config
        return noise_by_layer.get(name)

    if isinstance(model, PyramidTailR32):
        for index in range(1, 5):
            x = _strict_conv(
                model,
                x,
                index,
                scales=scales,
                input_bits=input_bits,
                noise_config=noise_for(f"conv{index}"),
                noise_training=noise_training,
            )
        h4 = x
        h5 = _strict_conv(
            model,
            h4,
            5,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv5"),
            noise_training=noise_training,
        )
        features = model._aggregate(h4, h5)
    elif isinstance(model, PatchPyramid53K):
        x = _strict_conv(
            model,
            model._space_to_depth(x),
            1,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv1"),
            noise_training=noise_training,
        )
        x = _strict_conv(
            model,
            model._space_to_depth(x),
            2,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv2"),
            noise_training=noise_training,
        )
        x = _strict_conv(
            model,
            model._space_to_depth(x),
            3,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv3"),
            noise_training=noise_training,
        )
        x = _strict_conv(
            model,
            x,
            4,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv4"),
            noise_training=noise_training,
        )
        h8 = _strict_conv(
            model,
            x,
            5,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv5"),
            noise_training=noise_training,
        )
        h4 = _strict_conv(
            model,
            model._space_to_depth(h8),
            6,
            scales=scales,
            input_bits=input_bits,
            noise_config=noise_for("conv6"),
            noise_training=noise_training,
        )
        features = model._aggregate(h8, h4)
    else:
        raise TypeError(f"unsupported patch-pyramid model type: {type(model).__name__}")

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
def collect_patch_pyramid_activation_scales(
    model: _PatchPyramidBase,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    input_bits: int,
    quantile: float = 0.999,
    max_batches: int = 32,
    max_values_per_layer: int = 200_000,
) -> dict[str, float]:
    """Calibrate the actual nonnegative input presented to every optical MVM."""

    if input_bits not in (2, 4, 8):
        raise ValueError("input_bits must be 2, 4, or 8")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must lie in (0,1]")
    if max_batches <= 0 or max_values_per_layer <= 0:
        raise ValueError("calibration limits must be positive")

    names = [f"conv{index}" for index in range(1, model.num_conv_layers + 1)] + ["head"]
    values: dict[str, list[Tensor]] = {name: [] for name in names}

    def retain(name: str, activation: Tensor) -> None:
        flat = activation.detach().to(torch.float32).reshape(-1).cpu()
        if flat.numel() > max_values_per_layer:
            positions = torch.linspace(0, flat.numel() - 1, max_values_per_layer).round().long()
            flat = flat[positions]
        values[name].append(flat)

    def ordinary_conv(x: Tensor, index: int) -> Tensor:
        retain(f"conv{index}", x)
        return model.relu(getattr(model, f"bn{index}")(getattr(model, f"conv{index}")(x)))

    was_training = model.training
    model.eval()
    for batch_index, (images, _) in enumerate(batches):
        if batch_index >= max_batches:
            break
        x = resize_student_input(images.to(device, non_blocking=True), model.image_size)
        if isinstance(model, PyramidTailR32):
            for index in range(1, 5):
                x = ordinary_conv(x, index)
            h4 = x
            h5 = ordinary_conv(h4, 5)
            features = model._aggregate(h4, h5)
        elif isinstance(model, PatchPyramid53K):
            x = ordinary_conv(model._space_to_depth(x), 1)
            x = ordinary_conv(model._space_to_depth(x), 2)
            x = ordinary_conv(model._space_to_depth(x), 3)
            x = ordinary_conv(x, 4)
            h8 = ordinary_conv(x, 5)
            h4 = ordinary_conv(model._space_to_depth(h8), 6)
            features = model._aggregate(h8, h4)
        else:
            raise TypeError(f"unsupported patch-pyramid model type: {type(model).__name__}")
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
        scales[name] = max(maximum, 1.0) / qmax
    return scales


@torch.no_grad()
def evaluate_patch_pyramid_strict_qat(
    model: _PatchPyramidBase,
    loader,
    *,
    device: torch.device,
    input_bits: int,
    activation_scales: Mapping[str, float],
    amp: bool,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_by_layer: Mapping[str, TorchLTSimNoiseLike | None] | None = None,
) -> dict[str, Any]:
    model.eval()
    confusion = torch.zeros(
        (model.num_classes, model.num_classes), dtype=torch.int64, device=device
    )
    loss_sum = 0.0
    total = 0
    for images, labels in loader:
        images = resize_student_input(
            images.to(device, non_blocking=True), model.image_size
        )
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = forward_patch_pyramid_strict_qat(
                model,
                images,
                activation_scales=activation_scales,
                input_bits=input_bits,
                noise_config=noise_config,
                noise_by_layer=noise_by_layer,
                noise_training=False,
            )
            loss = F.cross_entropy(logits, labels)
        predictions = logits.argmax(dim=1)
        indices = labels * model.num_classes + predictions
        confusion += torch.bincount(
            indices, minlength=model.num_classes * model.num_classes
        ).reshape(model.num_classes, model.num_classes)
        count = int(labels.numel())
        total += count
        loss_sum += float(loss.item()) * count
    metrics = confusion_metrics(confusion)
    metrics["loss"] = loss_sum / max(total, 1)
    metrics["samples"] = total
    return metrics
