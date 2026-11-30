"""Train-time structural reparameterization for the tiny TT100K student.

The classes in this module deliberately expose a richer *training* graph while
exporting exactly the existing :class:`TinyDistillNet` deployment graph.  All
auxiliary convolution/linear branches and their batch-normalization layers are
algebraically folded before strict QAT or LTsim inference.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .tiny_distill_net import TinyDistillNet, TinyDistillNetSpec


@dataclass(frozen=True)
class ReparamExportAudit:
    """Numerical and structural checks for one fused deployment model."""

    max_abs_error: float
    mean_abs_error: float
    training_parameters: int
    deployment_parameters: int
    deployment_has_auxiliary_keys: bool


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[Tensor, Tensor]:
    if bn.training:
        raise ValueError("batch normalization must be in eval mode before fusion")
    if conv.out_channels != bn.num_features:
        raise ValueError("convolution and batch normalization widths differ")
    bias = (
        conv.bias
        if conv.bias is not None
        else torch.zeros(conv.out_channels, device=conv.weight.device, dtype=conv.weight.dtype)
    )
    scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    weight = conv.weight * scale.reshape(-1, 1, 1, 1)
    folded_bias = (bias - bn.running_mean) * scale + bn.bias
    return weight, folded_bias


def _fold_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d) -> tuple[Tensor, Tensor]:
    if bn.training:
        raise ValueError("batch normalization must be in eval mode before fusion")
    if linear.out_features != bn.num_features:
        raise ValueError("linear and batch normalization widths differ")
    bias = (
        linear.bias
        if linear.bias is not None
        else torch.zeros(linear.out_features, device=linear.weight.device, dtype=linear.weight.dtype)
    )
    scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    return linear.weight * scale.reshape(-1, 1), (bias - bn.running_mean) * scale + bn.bias


def _embed_kernel(
    branch_weight: Tensor,
    *,
    target_kernel: tuple[int, int],
    target_padding: tuple[int, int],
    branch_padding: tuple[int, int],
) -> Tensor:
    """Embed a smaller branch kernel into the deployment kernel exactly."""

    if branch_weight.ndim != 4:
        raise ValueError("branch convolution weight must be rank four")
    branch_kernel = tuple(int(value) for value in branch_weight.shape[-2:])
    offsets = tuple(
        int(target_padding[axis]) - int(branch_padding[axis]) for axis in range(2)
    )
    if any(offset < 0 for offset in offsets):
        raise ValueError("branch padding cannot exceed deployment padding")
    if any(
        offsets[axis] + branch_kernel[axis] > target_kernel[axis]
        for axis in range(2)
    ):
        raise ValueError("branch kernel cannot be embedded into deployment kernel")
    result = branch_weight.new_zeros(
        (*branch_weight.shape[:2], *target_kernel)
    )
    top, left = offsets
    height, width = branch_kernel
    result[:, :, top : top + height, left : left + width] = branch_weight
    return result


def _zero_initialize_bn_output(bn: nn.modules.batchnorm._BatchNorm) -> None:
    nn.init.zeros_(bn.weight)
    nn.init.zeros_(bn.bias)


def _set_identity_bn(bn: nn.modules.batchnorm._BatchNorm) -> None:
    """Make an eval-mode BN and its differentiable fold exactly identity."""

    with torch.no_grad():
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0)
        bn.weight.fill_((1.0 + bn.eps) ** 0.5)
        bn.bias.zero_()
        bn.num_batches_tracked.zero_()


class ReparamConvBlock(nn.Module):
    """RepVGG-style Conv-BN block that fuses to one original convolution."""

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
        super().__init__()
        if conv.groups != 1 or conv.dilation != (1, 1):
            raise ValueError("reparameterized student currently requires dense dilation-1 conv")
        self.main_conv = deepcopy(conv)
        self.main_bn = deepcopy(bn)
        self.aux_conv = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=1,
            stride=conv.stride,
            padding=0,
            bias=False,
        )
        self.aux_bn = nn.BatchNorm2d(conv.out_channels)
        _zero_initialize_bn_output(self.aux_bn)
        self.identity_bn: nn.BatchNorm2d | None = None
        if (
            conv.in_channels == conv.out_channels
            and conv.stride == (1, 1)
            and conv.padding == (0, 0)
            and conv.kernel_size == (1, 1)
        ):
            self.identity_bn = nn.BatchNorm2d(conv.out_channels)
            _zero_initialize_bn_output(self.identity_bn)

    def forward(self, x: Tensor) -> Tensor:
        result = self.main_bn(self.main_conv(x)) + self.aux_bn(self.aux_conv(x))
        if self.identity_bn is not None:
            result = result + self.identity_bn(x)
        return result

    @torch.no_grad()
    def fused_parameters(self) -> tuple[Tensor, Tensor]:
        if self.training:
            raise ValueError("reparameterized block must be in eval mode before fusion")
        target_kernel = tuple(int(value) for value in self.main_conv.kernel_size)
        target_padding = tuple(int(value) for value in self.main_conv.padding)
        weight, bias = _fold_conv_bn(self.main_conv, self.main_bn)
        aux_weight, aux_bias = _fold_conv_bn(self.aux_conv, self.aux_bn)
        weight = weight + _embed_kernel(
            aux_weight,
            target_kernel=target_kernel,
            target_padding=target_padding,
            branch_padding=tuple(int(value) for value in self.aux_conv.padding),
        )
        bias = bias + aux_bias
        if self.identity_bn is not None:
            channels = self.main_conv.out_channels
            identity = weight.new_zeros((channels, channels, 1, 1))
            indices = torch.arange(channels, device=identity.device)
            identity[indices, indices, 0, 0] = 1.0
            identity_conv = nn.Conv2d(channels, channels, 1, bias=False).to(
                device=weight.device, dtype=weight.dtype
            )
            identity_conv.weight.copy_(identity)
            identity_weight, identity_bias = _fold_conv_bn(
                identity_conv, self.identity_bn
            )
            weight = weight + _embed_kernel(
                identity_weight,
                target_kernel=target_kernel,
                target_padding=target_padding,
                branch_padding=(0, 0),
            )
            bias = bias + identity_bias
        return weight, bias


class ReparamLinearHead(nn.Module):
    """RepFC-style auxiliary Linear-BN branch with exact dense fusion."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.main = deepcopy(linear)
        self.aux = nn.Linear(linear.in_features, linear.out_features, bias=False)
        self.aux_bn = nn.BatchNorm1d(linear.out_features)
        _zero_initialize_bn_output(self.aux_bn)

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x) + self.aux_bn(self.aux(x))

    @torch.no_grad()
    def fused_parameters(self) -> tuple[Tensor, Tensor]:
        if self.training:
            raise ValueError("reparameterized head must be in eval mode before fusion")
        aux_weight, aux_bias = _fold_linear_bn(self.aux, self.aux_bn)
        main_bias = (
            self.main.bias
            if self.main.bias is not None
            else torch.zeros(
                self.main.out_features,
                device=self.main.weight.device,
                dtype=self.main.weight.dtype,
            )
        )
        return self.main.weight + aux_weight, main_bias + aux_bias


class ReparamTinyDistillNet(nn.Module):
    """Training-only multi-branch form of :class:`TinyDistillNet`."""

    def __init__(self, source: TinyDistillNet) -> None:
        super().__init__()
        self.spec = source.spec
        self.blocks = nn.ModuleList(
            ReparamConvBlock(
                getattr(source, f"conv{index}"), getattr(source, f"bn{index}")
            )
            for index in range(1, source.num_conv_layers + 1)
        )
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool2d((self.spec.pooled_hw, self.spec.pooled_hw))
        self.flatten_dim = source.flatten_dim
        self.head = ReparamLinearHead(source.head)

    @property
    def num_conv_layers(self) -> int:
        return len(self.blocks)

    def forward_with_taps(self, x: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        taps: list[Tensor] = []
        tap_indices = {2, 4, self.num_conv_layers}
        for index, block in enumerate(self.blocks, start=1):
            x = self.relu(block(x))
            if index in tap_indices:
                taps.append(x)
        features = torch.flatten(self.pool(x), 1)
        return self.head(features), features, tuple(taps)

    def forward_features(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = self.relu(block(x))
        return torch.flatten(self.pool(x), 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def fuse_to_tiny(self) -> TinyDistillNet:
        if self.training:
            raise ValueError("model must be in eval mode before deployment fusion")
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        deploy = TinyDistillNet(self.spec).to(device=device, dtype=dtype)
        for index, block in enumerate(self.blocks, start=1):
            weight, bias = block.fused_parameters()
            conv = getattr(deploy, f"conv{index}")
            bn = getattr(deploy, f"bn{index}")
            conv.weight.copy_(weight)
            conv.bias.copy_(bias)
            _set_identity_bn(bn)
        head_weight, head_bias = self.head.fused_parameters()
        deploy.head.weight.copy_(head_weight)
        deploy.head.bias.copy_(head_bias)
        deploy.eval()
        return deploy


def teacher_forward_with_taps(
    teacher: nn.Module, x: Tensor
) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor]]:
    """Run the local ResNet teacher while exposing three train-only taps."""

    x = teacher.maxpool(teacher.relu(teacher.bn1(teacher.conv1(x))))
    x = teacher.layer1(x)
    x = teacher.layer2(x)
    tap2 = x
    x = teacher.layer3(x)
    tap3 = x
    x = teacher.layer4(x)
    tap4 = x
    features = torch.flatten(teacher.avgpool(x), 1)
    logits = teacher.fc(features)
    return logits, features, (tap2, tap3, tap4)


def _normalized_attention(feature: Tensor, target_hw: tuple[int, int]) -> Tensor:
    attention = feature.float().square().mean(dim=1, keepdim=True)
    if attention.shape[-2:] != target_hw:
        attention = F.interpolate(
            attention, size=target_hw, mode="bilinear", align_corners=False
        )
    attention = torch.flatten(attention, 1)
    return F.normalize(attention, p=2.0, dim=1, eps=1e-8)


def hierarchical_attention_distillation_loss(
    student_taps: Iterable[Tensor], teacher_taps: Iterable[Tensor]
) -> Tensor:
    """Channel-free, train-only attention transfer at three spatial scales."""

    student = tuple(student_taps)
    teacher = tuple(teacher_taps)
    if len(student) != len(teacher) or not student:
        raise ValueError("student and teacher need the same non-zero number of taps")
    losses = []
    for student_feature, teacher_feature in zip(student, teacher):
        target_hw = tuple(int(value) for value in student_feature.shape[-2:])
        student_attention = _normalized_attention(student_feature, target_hw)
        teacher_attention = _normalized_attention(teacher_feature, target_hw)
        losses.append(F.mse_loss(student_attention, teacher_attention))
    return torch.stack(losses).mean()


@torch.no_grad()
def audit_fused_export(
    model: ReparamTinyDistillNet, probe: Tensor
) -> tuple[TinyDistillNet, ReparamExportAudit]:
    """Fuse and compare the train/eval graph with the deployment graph."""

    model.eval()
    reference = model(probe)
    deploy = model.fuse_to_tiny()
    candidate = deploy(probe)
    difference = (reference - candidate).abs()
    deployment_has_auxiliary_keys = any(
        token in name
        for name in deploy.state_dict()
        for token in ("blocks", "aux", "identity_bn", "main_conv", "main_bn")
    )
    audit = ReparamExportAudit(
        max_abs_error=float(difference.max().item()),
        mean_abs_error=float(difference.mean().item()),
        training_parameters=sum(parameter.numel() for parameter in model.parameters()),
        deployment_parameters=sum(parameter.numel() for parameter in deploy.parameters()),
        deployment_has_auxiliary_keys=deployment_has_auxiliary_keys,
    )
    return deploy, audit

