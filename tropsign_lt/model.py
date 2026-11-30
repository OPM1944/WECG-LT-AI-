from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .ltsim_layers import LTSimMVMRunner


@dataclass(frozen=True)
class OpticalCNNSpec:
    in_channels: int = 3
    num_classes: int = 43
    image_size: int = 32
    channels: tuple[int, int, int] = (16, 32, 64)
    kernels: tuple[int, int, int] = (5, 3, 3)
    stride: int = 2


@dataclass(frozen=True)
class PooledOpticalCNNSpec:
    in_channels: int = 3
    num_classes: int = 43
    image_size: int = 32
    channels: tuple[int, int, int] = (16, 32, 64)
    dropout: float = 0.1
    early_pool: bool = False
    head_rank: int | None = None


class OpticalCNN(nn.Module):
    """Small CNN whose Conv/Linear operators can all be routed through LTsim."""

    def __init__(self, spec: OpticalCNNSpec | None = None):
        super().__init__()
        self.spec = spec or OpticalCNNSpec()
        c1, c2, c3 = self.spec.channels
        k1, k2, k3 = self.spec.kernels
        self.conv1 = nn.Conv2d(self.spec.in_channels, c1, k1, stride=self.spec.stride, padding=k1 // 2)
        self.conv2 = nn.Conv2d(c1, c2, k2, stride=self.spec.stride, padding=k2 // 2)
        self.conv3 = nn.Conv2d(c2, c3, k3, stride=self.spec.stride, padding=k3 // 2)
        final_hw = self.spec.image_size // (self.spec.stride**3)
        self.flatten_dim = c3 * final_hw * final_hw
        self.fc = nn.Linear(self.flatten_dim, self.spec.num_classes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_train(x)

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        return self.fc(x)

    @torch.no_grad()
    def forward_ltsim(
        self,
        x: torch.Tensor,
        runner: LTSimMVMRunner,
        *,
        collect_relu_masks: bool = False,
        return_preacts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | dict[str, object]:
        masks: list[torch.Tensor] = []
        preacts: list[torch.Tensor] = []
        layer_names: list[str] = []
        x = runner.conv2d(x, self.conv1)
        if collect_relu_masks or return_preacts:
            masks.append(x > 0)
        if return_preacts:
            preacts.append(x)
            layer_names.append("conv1")
        x = self.relu(x)
        x = runner.conv2d(x, self.conv2)
        if collect_relu_masks or return_preacts:
            masks.append(x > 0)
        if return_preacts:
            preacts.append(x)
            layer_names.append("conv2")
        x = self.relu(x)
        x = runner.conv2d(x, self.conv3)
        if collect_relu_masks or return_preacts:
            masks.append(x > 0)
        if return_preacts:
            preacts.append(x)
            layer_names.append("conv3")
        x = self.relu(x)
        x = torch.flatten(x, 1)
        logits = runner.linear(x, self.fc.weight.detach().t().contiguous(), self.fc.bias.detach())
        if return_preacts:
            return {
                "logits": logits,
                "masks": masks,
                "preacts": preacts,
                "layer_names": layer_names,
            }
        if collect_relu_masks:
            return logits, masks
        return logits


class PooledOpticalCNN(nn.Module):
    """BN+pool CNN with foldable Conv/BN and optical Conv/FC linear operators."""

    def __init__(self, spec: PooledOpticalCNNSpec | None = None):
        super().__init__()
        self.spec = spec or PooledOpticalCNNSpec()
        c1, c2, c3 = self.spec.channels
        self.conv1 = nn.Conv2d(self.spec.in_channels, c1, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c1, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(c1)
        self.conv3 = nn.Conv2d(c1, c2, 3, padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(c2)
        self.conv4 = nn.Conv2d(c2, c2, 3, padding=1, bias=True)
        self.bn4 = nn.BatchNorm2d(c2)
        self.conv5 = nn.Conv2d(c2, c3, 3, padding=1, bias=True)
        self.bn5 = nn.BatchNorm2d(c3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(self.spec.dropout)
        self.flatten_dim = c3 * (self.spec.image_size // 8) * (self.spec.image_size // 8)
        if self.spec.head_rank is None:
            self.fc = nn.Linear(self.flatten_dim, self.spec.num_classes)
        else:
            if self.spec.head_rank <= 0:
                raise ValueError("head_rank must be positive")
            self.fc1 = nn.Linear(self.flatten_dim, self.spec.head_rank)
            self.fc2 = nn.Linear(self.spec.head_rank, self.spec.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_train(x)

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        pool_after = (True, False, True, False, True) if self.spec.early_pool else (False, True, False, True, True)
        for idx, do_pool in enumerate(pool_after, start=1):
            x = self.relu(getattr(self, f"bn{idx}")(getattr(self, f"conv{idx}")(x)))
            if do_pool:
                x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        if self.spec.head_rank is None:
            return self.fc(x)
        return self.fc2(self.relu(self.fc1(x)))

    @torch.no_grad()
    def forward_ltsim(
        self,
        x: torch.Tensor,
        runner: LTSimMVMRunner,
        *,
        collect_relu_masks: bool = False,
        return_preacts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | dict[str, object]:
        masks: list[torch.Tensor] = []
        preacts: list[torch.Tensor] = []
        layer_names: list[str] = []
        pool_after = (True, False, True, False, True) if self.spec.early_pool else (False, True, False, True, True)
        for idx, do_pool in enumerate(pool_after, start=1):
            name = f"conv{idx}"
            conv = getattr(self, name)
            bn = getattr(self, f"bn{idx}")
            weight, bias = fold_conv_bn(conv, bn)
            x = runner.conv2d_params(
                x,
                weight,
                bias,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
            )
            if collect_relu_masks or return_preacts:
                masks.append(x > 0)
            if return_preacts:
                preacts.append(x)
                layer_names.append(name)
            x = self.relu(x)
            if do_pool:
                x = self.pool(x)
        x = torch.flatten(x, 1)
        if self.spec.head_rank is None:
            logits = runner.linear(x, self.fc.weight.detach().t().contiguous(), self.fc.bias.detach())
        else:
            x = runner.linear(x, self.fc1.weight.detach().t().contiguous(), self.fc1.bias.detach())
            x = self.relu(x)
            logits = runner.linear(x, self.fc2.weight.detach().t().contiguous(), self.fc2.bias.detach())
        if return_preacts:
            return {
                "logits": logits,
                "masks": masks,
                "preacts": preacts,
                "layer_names": layer_names,
            }
        if collect_relu_masks:
            return logits, masks
        return logits


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    if conv.bias is None:
        bias = torch.zeros(conv.out_channels, dtype=conv.weight.dtype, device=conv.weight.device)
    else:
        bias = conv.bias.detach()
    weight = conv.weight.detach()
    scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    folded_weight = weight * scale.reshape(-1, 1, 1, 1)
    folded_bias = bn.bias.detach() + (bias - bn.running_mean.detach()) * scale
    return folded_weight.contiguous(), folded_bias.contiguous()
