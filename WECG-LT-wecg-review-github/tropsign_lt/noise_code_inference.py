"""Native-shot accumulation, optical soft decoding, and sequential stopping."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .compiled_ltsim import CompiledLTSimModel, CompiledOpticalCodeDecoder
from .decoder_aggregation import validate_decoder_aggregation


@dataclass(frozen=True)
class SequentialStopConfig:
    checkpoints: tuple[int, ...] = (1, 2, 4, 8)
    margin_thresholds: tuple[float, ...] = (0.18, 0.14, 0.10, 0.0)
    match_thresholds: tuple[float, ...] = (0.66, 0.66, 0.66, 0.0)
    reject_match_threshold: float = 0.58
    beta_alpha: float = 0.5

    def validate(self) -> None:
        if not self.checkpoints or any(value <= 0 for value in self.checkpoints):
            raise ValueError("checkpoints must contain positive shot counts")
        if tuple(sorted(set(self.checkpoints))) != self.checkpoints:
            raise ValueError("checkpoints must be strictly increasing")
        if len(self.margin_thresholds) != len(self.checkpoints):
            raise ValueError("one margin threshold is required per checkpoint")
        if len(self.match_thresholds) != len(self.checkpoints):
            raise ValueError("one match threshold is required per checkpoint")
        if self.beta_alpha <= 0.0:
            raise ValueError("beta_alpha must be positive")
        if not 0.0 <= self.reject_match_threshold <= 1.0:
            raise ValueError("reject_match_threshold must lie in [0,1]")


@dataclass(frozen=True)
class NoiseCodeInferenceResult:
    prediction: Tensor
    accepted: Tensor
    shots_used: Tensor
    class_scores: Tensor
    bit_probabilities: Tensor
    top1_match: Tensor
    top2_margin: Tensor
    unknown_score: Tensor
    code_entropy: Tensor


def _binary_entropy(probabilities: Tensor) -> Tensor:
    p = probabilities.clamp(1e-7, 1.0 - 1e-7)
    return -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p)).mean(dim=1)


def run_noise_code_inference(
    model: CompiledLTSimModel,
    decoder: CompiledOpticalCodeDecoder,
    x: Tensor,
    *,
    bit_thresholds: Tensor | None = None,
    config: SequentialStopConfig | None = None,
    decoder_aggregation: str = "per_shot_scores",
) -> NoiseCodeInferenceResult:
    """Run only unfinished samples at later shot checkpoints.

    Every repeated observation reuses the exact same compiled weights, input
    crop, scales, biases, and codebook.  The only intended source of variation
    is the LTsim backend's stochastic output.
    """

    config = config or SequentialStopConfig()
    config.validate()
    decoder_aggregation = validate_decoder_aggregation(decoder_aggregation)
    if x.ndim != 4:
        raise ValueError("x must have shape [batch,channels,height,width]")
    batch = int(x.shape[0])
    if batch <= 0:
        raise ValueError("noise-code inference needs a non-empty batch")
    code_bits = decoder.code_bits
    if bit_thresholds is None:
        thresholds = torch.zeros(code_bits, dtype=torch.float32, device=x.device)
    else:
        thresholds = bit_thresholds.to(device=x.device, dtype=torch.float32).reshape(-1)
        if thresholds.numel() != code_bits:
            raise ValueError(f"bit_thresholds must contain {code_bits} values")

    counts = torch.zeros((batch, code_bits), dtype=torch.float32, device=x.device)
    accumulated_scores = torch.zeros(
        (batch, decoder.num_classes), dtype=torch.float32, device=x.device
    )
    shots_used = torch.zeros(batch, dtype=torch.long, device=x.device)
    prediction = torch.full((batch,), -1, dtype=torch.long, device=x.device)
    scores_final = torch.zeros((batch, decoder.num_classes), dtype=torch.float32, device=x.device)
    probabilities_final = torch.full((batch, code_bits), 0.5, dtype=torch.float32, device=x.device)
    match_final = torch.zeros(batch, dtype=torch.float32, device=x.device)
    margin_final = torch.zeros(batch, dtype=torch.float32, device=x.device)
    active = torch.arange(batch, dtype=torch.long, device=x.device)
    previous_checkpoint = 0

    for stage, checkpoint in enumerate(config.checkpoints):
        shots_this_stage = checkpoint - previous_checkpoint
        for _ in range(shots_this_stage):
            if active.numel() == 0:
                break
            logits = model(x.index_select(0, active))
            if logits.ndim != 2 or logits.shape[1] != code_bits:
                raise ValueError(f"compiled model must output [batch,{code_bits}] code logits")
            bits = logits > thresholds.reshape(1, -1)
            bit_values = bits.to(torch.float32)
            counts[active] += bit_values
            if decoder_aggregation == "per_shot_scores":
                accumulated_scores[active] += decoder(bit_values)
            shots_used[active] += 1
        if active.numel() == 0:
            break

        active_shots = shots_used[active].to(torch.float32).reshape(-1, 1)
        probabilities = (config.beta_alpha + counts[active]) / (2.0 * config.beta_alpha + active_shots)
        # Beta probabilities are retained for entropy and diagnostics. In the
        # default path every hard codeword is optically decoded at the same
        # full-scale amplitude, then its class scores are accumulated
        # electrically. This avoids attributing native decoder amplitude
        # non-homogeneity to stochastic multi-shot evidence.
        if decoder_aggregation == "per_shot_scores":
            normalized_scores = accumulated_scores[active] / float(code_bits * checkpoint)
        else:
            scores = decoder.decode_counts(counts[active], checkpoint)
            normalized_scores = scores / float(code_bits * checkpoint)
        top_values, top_indices = torch.topk(normalized_scores, k=min(2, decoder.num_classes), dim=1)
        top1 = top_values[:, 0]
        if top_values.shape[1] == 1:
            margin = top1
        else:
            margin = top1 - top_values[:, 1]

        scores_final[active] = normalized_scores
        probabilities_final[active] = probabilities
        prediction[active] = top_indices[:, 0]
        match_final[active] = top1
        margin_final[active] = margin

        is_last = stage == len(config.checkpoints) - 1
        stop = (
            (margin >= float(config.margin_thresholds[stage]))
            & (top1 >= float(config.match_thresholds[stage]))
        )
        if is_last:
            stop = torch.ones_like(stop, dtype=torch.bool)
        active = active[~stop]
        previous_checkpoint = checkpoint

    accepted = match_final >= float(config.reject_match_threshold)
    return NoiseCodeInferenceResult(
        prediction=prediction,
        accepted=accepted,
        shots_used=shots_used,
        class_scores=scores_final,
        bit_probabilities=probabilities_final,
        top1_match=match_final,
        top2_margin=margin_final,
        unknown_score=1.0 - match_final,
        code_entropy=_binary_entropy(probabilities_final),
    )
