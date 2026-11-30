"""BMRS-N channel gates for LTsim-aware dense structured pruning.

The Bayesian gates in this module are training/calibration objects only.  A
gate follows the truncated log-normal posterior and log-uniform prior used by
BMRS-N (Wright, Igel, and Selvan, NeurIPS 2024).  Once a fixed channel budget
has been selected from the Bayesian model-reduction evidence, expected gates
are folded into the following dense operator and the ordinary dependency-safe
export in :mod:`tropsign_lt.structured_dense_pruning` removes whole channels.

Consequently, no stochastic gate, mask, sparse tensor, or electric matrix
operation is present in the deployment model.  LTsim output-code noise is a
separate argument to the strict-QAT forward and must not be conflated with the
variational multiplicative gate noise.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .electric_noise import TorchLTSimNoiseConfig
from .qat import (
    fold_conv_bn_differentiable,
    quantized_conv2d_ste,
    quantized_linear_ste,
)
from .tiny_distill_net import TinyDistillNet, TinyDistillNetSpec


def _normal_cdf(value: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(value / math.sqrt(2.0)))


def _normal_icdf(value: Tensor) -> Tensor:
    return torch.special.ndtri(value)


@dataclass(frozen=True)
class BMRSGateAudit:
    layer: int
    channels: int
    automatic_pruned_channels: int
    expected_gate_min: float
    expected_gate_mean: float
    expected_gate_max: float
    delta_free_energy_min: float
    delta_free_energy_mean: float
    delta_free_energy_max: float


class BMRSNChannelGate(nn.Module):
    """Truncated log-normal multiplicative gate with BMRS-N evidence.

    ``mu`` and ``logsigma`` parameterize a normal distribution in log-gate
    space, truncated to ``[a, b]``.  The default interval maps to positive
    gates in ``[exp(-20), 1]``.  BMRS-N compares this posterior with a reduced
    prior concentrated near ``a``.  A non-negative change in log evidence
    means that pruning is favored by the automatic BMRS rule.
    """

    def __init__(
        self,
        channels: int,
        *,
        a: float = -20.0,
        b: float = 0.0,
        init_mu: float = 0.0,
        init_logsigma: float = -5.0,
        log_sigma_min: float = -20.0,
        log_sigma_max: float = 5.0,
        pruning_sigma: float = math.sqrt(1e-12),
        numerical_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive")
        if not a < b <= 0.0:
            raise ValueError("BMRS log-gate bounds must satisfy a < b <= 0")
        if pruning_sigma <= 0.0 or numerical_eps <= 0.0:
            raise ValueError("BMRS numerical scales must be positive")
        self.channels = int(channels)
        self.a = float(a)
        self.b = float(b)
        self.log_sigma_min = float(log_sigma_min)
        self.log_sigma_max = float(log_sigma_max)
        self.pruning_sigma = float(pruning_sigma)
        self.numerical_eps = float(numerical_eps)
        self.mu = nn.Parameter(torch.full((self.channels,), float(init_mu)))
        self.logsigma = nn.Parameter(
            torch.full((self.channels,), float(init_logsigma))
        )

    def posterior_sigma(self) -> Tensor:
        return self.logsigma.clamp(
            min=self.log_sigma_min, max=self.log_sigma_max
        ).exp()

    def _truncation_mass(self, mu: Tensor, sigma: Tensor) -> Tensor:
        alpha = (self.a - mu) / sigma
        beta = (self.b - mu) / sigma
        return (_normal_cdf(beta) - _normal_cdf(alpha)).clamp_min(
            torch.finfo(mu.dtype).tiny
        )

    def sample_like(self, activation: Tensor) -> Tensor:
        """Draw the BMRS variational gate using inverse-CDF sampling.

        As in the reference BMRS implementation, posterior parameters are tied
        per output channel while independent variational observations are
        drawn across batch and spatial positions.
        """

        if activation.ndim < 2 or activation.shape[1] != self.channels:
            raise ValueError("activation channel width does not match BMRS gate")
        dtype = activation.dtype
        mu = self.mu.to(device=activation.device, dtype=dtype).reshape(
            (1, -1) + (1,) * (activation.ndim - 2)
        )
        sigma = self.posterior_sigma().to(
            device=activation.device, dtype=dtype
        ).reshape((1, -1) + (1,) * (activation.ndim - 2))
        mu = mu.expand_as(activation)
        sigma = sigma.expand_as(activation)
        alpha = (self.a - mu) / sigma
        beta = (self.b - mu) / sigma
        cdf_alpha = _normal_cdf(alpha)
        mass = _normal_cdf(beta) - cdf_alpha
        uniform = torch.rand_like(activation)
        probability = (cdf_alpha + uniform * mass).clamp(
            min=self.numerical_eps, max=1.0 - self.numerical_eps
        )
        log_gate = (mu + sigma * _normal_icdf(probability)).clamp(
            min=self.a, max=self.b
        )
        return log_gate.exp()

    def expected_value(self) -> Tensor:
        """Analytic expectation of the truncated log-normal gate."""

        # Float64 avoids cancellation near the upper truncation boundary.
        mu = self.mu.to(torch.float64)
        sigma = self.posterior_sigma().to(torch.float64)
        mass = self._truncation_mass(mu, sigma)
        shifted_upper = (self.b - mu - sigma.square()) / sigma
        shifted_lower = (self.a - mu - sigma.square()) / sigma
        shifted_mass = (_normal_cdf(shifted_upper) - _normal_cdf(shifted_lower)).clamp_min(
            torch.finfo(torch.float64).tiny
        )
        expectation = torch.exp(mu + 0.5 * sigma.square()) * shifted_mass / mass
        return expectation.to(dtype=self.mu.dtype)

    def kl_elements(self) -> Tensor:
        """KL(q(log gate) || LogUniform[a,b]) for each channel."""

        mu = self.mu.to(torch.float64)
        sigma = self.posterior_sigma().to(torch.float64)
        alpha = (self.a - mu) / sigma
        beta = (self.b - mu) / sigma
        mass = self._truncation_mass(mu, sigma)
        pdf_alpha = torch.exp(-0.5 * alpha.square()) / math.sqrt(2.0 * math.pi)
        pdf_beta = torch.exp(-0.5 * beta.square()) / math.sqrt(2.0 * math.pi)
        term1 = (
            -torch.log(sigma)
            - torch.log(mass)
            - 0.5 * math.log(2.0 * math.pi * math.e)
            + math.log(self.b - self.a)
        )
        term2 = (alpha * pdf_alpha - beta * pdf_beta) / (2.0 * mass)
        return (term1 - term2).to(dtype=self.mu.dtype)

    def kl_mean(self) -> Tensor:
        return self.kl_elements().mean()

    def delta_free_energy(
        self,
        *,
        reduced_mu: float | None = None,
        reduced_sigma: float | None = None,
    ) -> Tensor:
        """Return the BMRS-N change in log evidence for pruning each channel.

        This is the closed-form approximate-Dirac BMRS-N calculation from the
        authors' reference implementation, evaluated without its hard-coded
        CUDA placement.  ``delta_F >= 0`` favors the reduced (pruned) model.
        """

        mu_q = self.mu.to(torch.float64)
        var_q = self.posterior_sigma().to(torch.float64).square()
        mu_pt = float(self.a if reduced_mu is None else reduced_mu)
        sigma_pt = float(
            self.pruning_sigma if reduced_sigma is None else reduced_sigma
        )
        if sigma_pt <= 0.0:
            raise ValueError("reduced prior sigma must be positive")
        sigma_pt_tensor = torch.as_tensor(
            sigma_pt, device=mu_q.device, dtype=mu_q.dtype
        )
        var_qt = 1.0 / (1.0 / var_q + 1.0 / sigma_pt_tensor.square())
        mu_qt = var_qt * (
            mu_q / var_q + mu_pt / sigma_pt_tensor.square()
        )

        def mass(mu: Tensor, sigma: Tensor) -> Tensor:
            alpha = (self.a - mu) / sigma
            beta = (self.b - mu) / sigma
            return (_normal_cdf(beta) - _normal_cdf(alpha)).clamp_min(
                torch.finfo(torch.float64).tiny
            )

        z_q = mass(mu_q, var_q.sqrt())
        mu_pt_tensor = torch.full_like(mu_q, mu_pt)
        sigma_pt_vector = torch.full_like(mu_q, sigma_pt)
        z_pt = mass(mu_pt_tensor, sigma_pt_vector)
        z_qt = mass(mu_qt, var_qt.sqrt())

        term1 = torch.log(z_qt * (self.b - self.a) / (z_q * z_pt))
        term2 = 0.5 * torch.log(
            var_qt / (var_q * sigma_pt_tensor.square())
        )
        term4 = mu_pt**2 / sigma_pt_tensor.square() - mu_qt.square() / var_qt
        term3 = -0.5 * (mu_q.square() / var_q + term4)
        return term1 + term2 + term3

    def retention_score(self) -> Tensor:
        """Budgeted importance: larger values are stronger evidence to keep."""

        return -self.delta_free_energy()

    def automatic_keep_mask(self) -> Tensor:
        return self.delta_free_energy() < 0.0

    def audit(self, layer: int) -> BMRSGateAudit:
        expected = self.expected_value().detach().to(torch.float64)
        delta = self.delta_free_energy().detach().to(torch.float64)
        return BMRSGateAudit(
            layer=int(layer),
            channels=self.channels,
            automatic_pruned_channels=int((delta >= 0.0).sum().item()),
            expected_gate_min=float(expected.min().item()),
            expected_gate_mean=float(expected.mean().item()),
            expected_gate_max=float(expected.max().item()),
            delta_free_energy_min=float(delta.min().item()),
            delta_free_energy_mean=float(delta.mean().item()),
            delta_free_energy_max=float(delta.max().item()),
        )

    def forward(self, activation: Tensor, *, stochastic: bool | None = None) -> Tensor:
        use_samples = self.training if stochastic is None else bool(stochastic)
        if use_samples:
            gate = self.sample_like(activation)
        else:
            gate = self.expected_value().to(
                device=activation.device, dtype=activation.dtype
            ).reshape((1, -1) + (1,) * (activation.ndim - 2))
        return activation * gate


class BMRSStrictQATProbe(nn.Module):
    """Strict-QAT TinyDistillNet with train-only BMRS channel gates."""

    def __init__(
        self,
        source: TinyDistillNet,
        *,
        activation_scales: Mapping[str, float],
        input_bits: int = 4,
        gated_layers: Sequence[int] = (5, 6),
        freeze_source: bool = True,
    ) -> None:
        super().__init__()
        if input_bits not in (2, 4, 8):
            raise ValueError("input_bits must be 2, 4, or 8")
        gated = tuple(sorted({int(value) for value in gated_layers}))
        if not gated or gated[0] < 1 or gated[-1] > source.num_conv_layers:
            raise ValueError("invalid BMRS gated layer set")
        expected = {
            *(f"conv{index}" for index in range(1, source.num_conv_layers + 1)),
            "head",
        }
        missing = sorted(expected.difference(activation_scales))
        if missing:
            raise ValueError(f"missing fixed activation scales: {missing}")
        self.model = deepcopy(source)
        if freeze_source:
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        self.activation_scales = {
            name: float(value) for name, value in activation_scales.items()
        }
        self.input_bits = int(input_bits)
        self.gated_layers = gated
        self.freeze_source = bool(freeze_source)
        self.gates = nn.ModuleDict(
            {
                str(layer): BMRSNChannelGate(source.spec.channels[layer - 1])
                for layer in gated
            }
        )

    @property
    def spec(self) -> TinyDistillNetSpec:
        return self.model.spec

    def kl_mean(self) -> Tensor:
        return torch.stack([gate.kl_mean() for gate in self.gates.values()]).mean()

    def expected_gates(self) -> dict[int, Tensor]:
        return {
            int(layer): gate.expected_value().detach()
            for layer, gate in self.gates.items()
        }

    def bmrs_importance(self) -> tuple[Tensor, ...]:
        scores: list[Tensor] = []
        for layer, channels in enumerate(self.spec.channels, start=1):
            if str(layer) in self.gates:
                score = self.gates[str(layer)].retention_score().detach()
            else:
                score = torch.ones(channels, dtype=torch.float64)
            scores.append(score.to(torch.float32).cpu())
        return tuple(scores)

    def gate_audits(self) -> tuple[BMRSGateAudit, ...]:
        return tuple(
            self.gates[str(layer)].audit(layer) for layer in self.gated_layers
        )

    def forward(
        self,
        x: Tensor,
        *,
        stochastic_gates: bool,
        noise_config: TorchLTSimNoiseConfig | None = None,
        noise_training: bool = True,
    ) -> Tensor:
        for index in range(1, self.model.num_conv_layers + 1):
            weight, bias, stride, padding, dilation = fold_conv_bn_differentiable(
                self.model, index
            )
            x = quantized_conv2d_ste(
                x,
                weight,
                bias,
                stride,
                padding,
                dilation,
                input_bits=self.input_bits,
                fixed_activation_scale=self.activation_scales[f"conv{index}"],
                noise_config=noise_config,
                noise_training=noise_training,
            )
            x = self.model.relu(x)
            gate = self.gates[str(index)] if str(index) in self.gates else None
            if gate is not None:
                x = gate(x, stochastic=stochastic_gates)
        features = torch.flatten(self.model.pool(x), 1)
        return quantized_linear_ste(
            features,
            self.model.head.weight,
            self.model.head.bias,
            input_bits=self.input_bits,
            fixed_activation_scale=self.activation_scales["head"],
            noise_config=noise_config,
            noise_training=noise_training,
        )

    @torch.no_grad()
    def materialize_expected_dense_source(self) -> TinyDistillNet:
        """Fold expected positive gates into following ordinary operators."""

        dense = deepcopy(self.model)
        for layer in self.gated_layers:
            gate = self.gates[str(layer)].expected_value().to(
                device=next(dense.parameters()).device,
                dtype=next(dense.parameters()).dtype,
            )
            if layer < dense.num_conv_layers:
                following = getattr(dense, f"conv{layer + 1}")
                following.weight.mul_(gate.reshape(1, -1, 1, 1))
            else:
                head = dense.head.weight.reshape(
                    dense.spec.num_classes,
                    dense.spec.channels[-1],
                    dense.spec.pooled_hw,
                    dense.spec.pooled_hw,
                )
                head.mul_(gate.reshape(1, -1, 1, 1))
        return dense


def bmrs_gate_parameter_count(probe: BMRSStrictQATProbe) -> int:
    return sum(
        parameter.numel()
        for gate in probe.gates.values()
        for parameter in gate.parameters()
        if parameter.requires_grad
    )

