"""Prediction-preserving stage timing for compiled tiny LTsim inference."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
import time
from typing import Any, Sequence

import torch
from torch import Tensor

from .tiny_compiled_ltsim import CompiledTinyDistillLTSim


@dataclass(frozen=True)
class SimulatorCallTiming:
    elapsed_s: float
    input_shape: tuple[int, ...]
    weight_shape: tuple[int, ...]
    input_type: str


class TimedSimulator:
    """Measure only the delegated LTsim call without changing its inputs."""

    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate
        self.calls: list[SimulatorCallTiming] = []

    def __call__(self, x: Any, w: Any, *, inputType: str = "uint4") -> Any:
        started = time.perf_counter()
        result = self.delegate(x, w, inputType=inputType)
        elapsed_s = time.perf_counter() - started
        self.calls.append(
            SimulatorCallTiming(
                elapsed_s=float(elapsed_s),
                input_shape=tuple(int(value) for value in x.shape),
                weight_shape=tuple(int(value) for value in w.shape),
                input_type=str(inputType),
            )
        )
        return result

    def clear(self) -> None:
        self.calls.clear()


def _single_new_call(
    timed_simulator: TimedSimulator,
    start_index: int,
) -> SimulatorCallTiming:
    new_calls = timed_simulator.calls[start_index:]
    if len(new_calls) != 1:
        raise RuntimeError(f"expected one simulator call, observed {len(new_calls)}")
    return new_calls[0]


@torch.no_grad()
def profiled_compiled_forward(
    compiled: CompiledTinyDistillLTSim,
    x: Tensor,
    timed_simulator: TimedSimulator,
) -> tuple[Tensor, dict[str, object]]:
    """Run the exact compiled operations while timing every optical layer."""

    forward_started = time.perf_counter()
    layer_rows: list[dict[str, object]] = []
    for index, conv in enumerate(compiled.convs, start=1):
        call_start_index = len(timed_simulator.calls)
        layer_started = time.perf_counter()
        x = compiled.runner.conv2d_cached(
            x,
            conv.cache,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            activation_scale=conv.activation_scale,
        )
        x = compiled._add_bias_correction(x, conv.bias_correction)
        x = compiled.model.relu(x)
        layer_elapsed_s = time.perf_counter() - layer_started
        simulator_call = _single_new_call(timed_simulator, call_start_index)
        layer_rows.append(
            _layer_row(
                name=f"conv{index}",
                layer_elapsed_s=layer_elapsed_s,
                simulator_call=simulator_call,
            )
        )

    pool_started = time.perf_counter()
    features = torch.flatten(compiled.model.pool(x), 1)
    pool_elapsed_s = time.perf_counter() - pool_started

    call_start_index = len(timed_simulator.calls)
    head_started = time.perf_counter()
    logits = compiled.runner.linear_cached(
        features,
        compiled.head_cache,
        activation_scale=compiled.head_activation_scale,
    )
    logits = compiled._add_bias_correction(logits, compiled.head_bias_correction)
    head_elapsed_s = time.perf_counter() - head_started
    simulator_call = _single_new_call(timed_simulator, call_start_index)
    layer_rows.append(
        _layer_row(
            name="head",
            layer_elapsed_s=head_elapsed_s,
            simulator_call=simulator_call,
        )
    )

    forward_elapsed_s = time.perf_counter() - forward_started
    layer_elapsed_total_s = sum(float(row["layer_elapsed_s"]) for row in layer_rows)
    simulator_total_s = sum(float(row["simulator_elapsed_s"]) for row in layer_rows)
    accounted_s = layer_elapsed_total_s + pool_elapsed_s
    profile = {
        "forward_elapsed_s": float(forward_elapsed_s),
        "simulator_total_s": float(simulator_total_s),
        "host_total_s": float(max(0.0, forward_elapsed_s - simulator_total_s)),
        "pool_elapsed_s": float(pool_elapsed_s),
        "unattributed_timer_s": float(max(0.0, forward_elapsed_s - accounted_s)),
        "layers": layer_rows,
    }
    return logits, profile


def _layer_row(
    *,
    name: str,
    layer_elapsed_s: float,
    simulator_call: SimulatorCallTiming,
) -> dict[str, object]:
    input_shape = simulator_call.input_shape
    weight_shape = simulator_call.weight_shape
    rows = int(math.prod(input_shape[:-1]))
    k = int(input_shape[-1])
    n = int(weight_shape[-1])
    return {
        "name": name,
        "layer_elapsed_s": float(layer_elapsed_s),
        "simulator_elapsed_s": float(simulator_call.elapsed_s),
        "host_residual_s": float(max(0.0, layer_elapsed_s - simulator_call.elapsed_s)),
        "input_shape": list(input_shape),
        "weight_shape": list(weight_shape),
        "input_type": simulator_call.input_type,
        "rows": rows,
        "padded_k": k,
        "padded_n": n,
        "submitted_macs": int(rows * k * n),
    }


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot summarize an empty timing vector")
    position = min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
    return float(ordered[position])


def timing_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty timing vector")
    return {
        "mean_s": float(statistics.fmean(values)),
        "median_s": float(statistics.median(values)),
        "p95_s": _percentile(values, 0.95),
        "total_s": float(sum(values)),
    }


def summarize_profiles(profiles: Sequence[dict[str, object]]) -> dict[str, object]:
    if not profiles:
        raise ValueError("at least one profile is required")
    layer_names = [str(row["name"]) for row in profiles[0]["layers"]]  # type: ignore[index]
    rows_by_name: dict[str, list[dict[str, object]]] = {name: [] for name in layer_names}
    for profile in profiles:
        rows = list(profile["layers"])  # type: ignore[arg-type]
        names = [str(row["name"]) for row in rows]
        if names != layer_names:
            raise ValueError("profile layer order changed across samples")
        for row in rows:
            rows_by_name[str(row["name"])].append(row)

    layers = []
    for name in layer_names:
        rows = rows_by_name[name]
        first = rows[0]
        layers.append(
            {
                "name": name,
                "input_shape": first["input_shape"],
                "weight_shape": first["weight_shape"],
                "rows": first["rows"],
                "padded_k": first["padded_k"],
                "padded_n": first["padded_n"],
                "submitted_macs": first["submitted_macs"],
                "layer_elapsed": timing_summary([float(row["layer_elapsed_s"]) for row in rows]),
                "simulator_elapsed": timing_summary(
                    [float(row["simulator_elapsed_s"]) for row in rows]
                ),
                "host_residual": timing_summary([float(row["host_residual_s"]) for row in rows]),
            }
        )

    return {
        "samples": len(profiles),
        "forward_elapsed": timing_summary(
            [float(profile["forward_elapsed_s"]) for profile in profiles]
        ),
        "simulator_total": timing_summary(
            [float(profile["simulator_total_s"]) for profile in profiles]
        ),
        "host_total": timing_summary([float(profile["host_total_s"]) for profile in profiles]),
        "pool_elapsed": timing_summary([float(profile["pool_elapsed_s"]) for profile in profiles]),
        "layers": layers,
    }


def reduction_fraction(baseline: float, candidate: float) -> float:
    if baseline <= 0.0:
        raise ValueError("baseline timing must be positive")
    return float(1.0 - candidate / baseline)

