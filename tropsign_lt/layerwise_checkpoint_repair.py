"""Exact layer-group transplantation between compatible checkpoints."""

from __future__ import annotations

from typing import Mapping, Sequence

from torch import Tensor


def layer_prefixes(layer_indices: Sequence[int]) -> tuple[str, ...]:
    values = sorted({int(index) for index in layer_indices})
    if not values or any(index < 1 or index > 5 for index in values):
        raise ValueError("PyramidTail layer indices must lie in [1,5]")
    return tuple(prefix for index in values for prefix in (f"conv{index}.", f"bn{index}."))


def transplant_layers(
    base: Mapping[str, Tensor],
    donor: Mapping[str, Tensor],
    *,
    layer_indices: Sequence[int],
) -> tuple[dict[str, Tensor], dict[str, int | float | list[int]]]:
    """Copy complete Conv+BN state groups from donor into base."""

    if base.keys() != donor.keys():
        raise ValueError("base and donor state dictionaries have different keys")
    prefixes = layer_prefixes(layer_indices)
    selected = [name for name in base if name.startswith(prefixes)]
    if not selected:
        raise ValueError("layer selection contains no state tensors")
    result: dict[str, Tensor] = {}
    changed_values = 0
    selected_values = 0
    for name, base_value in base.items():
        donor_value = donor[name]
        if base_value.shape != donor_value.shape or base_value.dtype != donor_value.dtype:
            raise ValueError(f"state mismatch for {name}")
        use_donor = name in selected
        value = donor_value if use_donor else base_value
        result[name] = value.detach().cpu().clone()
        if use_donor:
            selected_values += value.numel()
            changed_values += int((base_value.detach().cpu() != donor_value.detach().cpu()).sum())
    return result, {
        "layer_indices": sorted({int(index) for index in layer_indices}),
        "selected_state_tensors": len(selected),
        "selected_values": selected_values,
        "changed_values": changed_values,
        "changed_fraction": changed_values / max(selected_values, 1),
    }
