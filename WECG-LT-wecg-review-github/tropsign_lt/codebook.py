"""Error-correcting output codes and the fixed nonnegative optical decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class CodebookAudit:
    num_classes: int
    code_bits: int
    minimum_hamming_distance: int
    maximum_hamming_distance: int
    ideal_independent_hard_error_radius: int
    constant_columns: int
    minimum_column_minority_count: int
    maximum_column_minority_count: int


def sylvester_hadamard(order: int = 64, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Construct a Sylvester Hadamard matrix with entries in ``{-1,+1}``."""

    if order <= 0 or order & (order - 1):
        raise ValueError("Hadamard order must be a positive power of two")
    matrix = torch.ones((1, 1), dtype=dtype)
    while matrix.shape[0] < order:
        matrix = torch.cat(
            (
                torch.cat((matrix, matrix), dim=1),
                torch.cat((matrix, -matrix), dim=1),
            ),
            dim=0,
        )
    return matrix


def hadamard_codebook(
    num_classes: int,
    *,
    code_bits: int = 64,
    row_indices: list[int] | tuple[int, ...] | None = None,
    balance_columns: bool = True,
) -> Tensor:
    """Return class codewords as float ``0/1`` rows.

    Row zero is constant and is excluded by default.  A 64-bit Sylvester
    matrix therefore supplies at most 63 nonconstant codewords.
    """

    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    matrix = sylvester_hadamard(code_bits)
    if row_indices is None:
        if num_classes > code_bits - 1:
            raise ValueError("not enough nonconstant Hadamard rows for requested classes")
        selected = list(range(1, num_classes + 1))
    else:
        selected = [int(index) for index in row_indices]
        if len(selected) != num_classes or len(set(selected)) != num_classes:
            raise ValueError("row_indices must contain one unique row per class")
        if any(index <= 0 or index >= code_bits for index in selected):
            raise ValueError("row_indices must select nonconstant rows in [1, code_bits)")
    rows = matrix[selected]
    if balance_columns:
        # Complementing a whole class codeword multiplies one Hadamard row by
        # -1.  Orthogonality and the exact pairwise distance are preserved,
        # while a deterministic small search avoids wasting a normalized
        # all-one output column for realistic class counts.
        generator = torch.Generator().manual_seed(0x4E434C54 + code_bits + num_classes)
        best_rows = rows
        best_score = (-1, -1)
        for _ in range(8):
            signs = torch.where(
                torch.rand(num_classes, generator=generator) < 0.5,
                -torch.ones(num_classes, dtype=rows.dtype),
                torch.ones(num_classes, dtype=rows.dtype),
            )
            candidate = rows * signs.reshape(-1, 1)
            positive = (candidate > 0).sum(dim=0)
            minority = torch.minimum(positive, num_classes - positive)
            score = (int(minority.min().item()), int(minority.sum().item()))
            if score > best_score:
                best_score = score
                best_rows = candidate
        rows = best_rows
    return ((rows + 1.0) * 0.5).contiguous()


def pairwise_hamming_distances(codebook: Tensor) -> Tensor:
    if codebook.ndim != 2:
        raise ValueError("codebook must have shape [classes, bits]")
    bits = codebook > 0.5
    return (bits[:, None, :] != bits[None, :, :]).sum(dim=2).to(torch.int64)


def audit_codebook(codebook: Tensor) -> CodebookAudit:
    distances = pairwise_hamming_distances(codebook)
    classes, bits = codebook.shape
    off_diagonal = distances[~torch.eye(classes, dtype=torch.bool, device=distances.device)]
    minimum = int(off_diagonal.min().item())
    maximum = int(off_diagonal.max().item())
    positive = (codebook > 0.5).sum(dim=0)
    minority = torch.minimum(positive, classes - positive)
    return CodebookAudit(
        num_classes=int(classes),
        code_bits=int(bits),
        minimum_hamming_distance=minimum,
        maximum_hamming_distance=maximum,
        ideal_independent_hard_error_radius=max((minimum - 1) // 2, 0),
        constant_columns=int((minority == 0).sum().item()),
        minimum_column_minority_count=int(minority.min().item()),
        maximum_column_minority_count=int(minority.max().item()),
    )


def class_code_targets(labels: Tensor, codebook: Tensor) -> Tensor:
    if labels.ndim != 1:
        raise ValueError("labels must have shape [batch]")
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= codebook.shape[0]):
        raise ValueError("labels fall outside the codebook")
    return codebook.to(device=labels.device, dtype=torch.float32)[labels.to(torch.long)]


def build_decoder_weight_in_out(codebook: Tensor, *, padded_outputs: int | None = 48) -> Tensor:
    """Build the fixed nonnegative ``[2B, padded_classes]`` MVM matrix."""

    if codebook.ndim != 2:
        raise ValueError("codebook must have shape [classes, bits]")
    classes, _ = codebook.shape
    outputs = classes if padded_outputs is None else int(padded_outputs)
    if outputs < classes:
        raise ValueError("padded_outputs cannot be smaller than the number of classes")
    code = (codebook > 0.5).to(torch.float32)
    decoder = torch.cat((code, 1.0 - code), dim=1).t().contiguous()
    if outputs > classes:
        decoder = torch.cat(
            (decoder, torch.zeros(decoder.shape[0], outputs - classes, dtype=decoder.dtype)),
            dim=1,
        )
    return decoder


def soft_code_scores(bit_probabilities: Tensor, codebook: Tensor) -> Tensor:
    """Electrical reference for expected codeword matches.

    Final strict inference uses :func:`build_decoder_weight_in_out` through
    LTsim.  This reference is retained for training and exact unit tests.
    A probability near 0.5 adds almost the same constant to every class and
    therefore contributes almost nothing to the class margin.
    """

    if bit_probabilities.ndim != 2 or codebook.ndim != 2:
        raise ValueError("bit_probabilities and codebook must both be rank two")
    if bit_probabilities.shape[1] != codebook.shape[1]:
        raise ValueError("bit probability width does not match codebook width")
    p = bit_probabilities.to(torch.float32)
    code = codebook.to(device=p.device, dtype=p.dtype)
    return p @ code.t() + (1.0 - p) @ (1.0 - code).t()


def optical_decoder_reference(
    bit_probabilities: Tensor,
    decoder_weight_in_out: Tensor,
    *,
    num_classes: int,
) -> Tensor:
    if bit_probabilities.ndim != 2:
        raise ValueError("bit_probabilities must have shape [batch, bits]")
    decoder_input = torch.cat((bit_probabilities, 1.0 - bit_probabilities), dim=1)
    if decoder_input.shape[1] != decoder_weight_in_out.shape[0]:
        raise ValueError("decoder input and matrix dimensions disagree")
    return (decoder_input @ decoder_weight_in_out.to(decoder_input))[:, :num_classes]


def hard_hamming_decode(bits: Tensor, codebook: Tensor) -> tuple[Tensor, Tensor]:
    if bits.ndim != 2 or codebook.ndim != 2 or bits.shape[1] != codebook.shape[1]:
        raise ValueError("bits and codebook must have shapes [batch,B] and [classes,B]")
    bit_values = bits > 0.5
    code_values = codebook.to(device=bits.device) > 0.5
    distances = (bit_values[:, None, :] != code_values[None, :, :]).sum(dim=2)
    minimum, prediction = distances.min(dim=1)
    return prediction, minimum


def calibrate_bit_thresholds(
    code_logits: Tensor,
    labels: Tensor,
    codebook: Tensor,
) -> Tensor:
    """Estimate one robust decision threshold per optical output channel.

    The midpoint between target-0 and target-1 medians absorbs persistent
    per-channel offsets.  It is intentionally calibrated on held-out or
    training-calibration data, never on the final test set.
    """

    if code_logits.ndim != 2 or labels.ndim != 1:
        raise ValueError("code_logits must be [N,B] and labels must be [N]")
    if code_logits.shape[0] != labels.shape[0] or code_logits.shape[1] != codebook.shape[1]:
        raise ValueError("calibration tensor shapes disagree")
    targets = class_code_targets(labels, codebook).to(device=code_logits.device)
    thresholds: list[Tensor] = []
    for bit in range(code_logits.shape[1]):
        zeros = code_logits[targets[:, bit] < 0.5, bit]
        ones = code_logits[targets[:, bit] > 0.5, bit]
        if zeros.numel() == 0 or ones.numel() == 0:
            thresholds.append(code_logits[:, bit].median())
        else:
            thresholds.append(0.5 * (zeros.median() + ones.median()))
    return torch.stack(thresholds).detach().to(torch.float32)
