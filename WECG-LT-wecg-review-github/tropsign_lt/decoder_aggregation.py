"""Multi-shot optical-decoder aggregation contracts."""

from __future__ import annotations


DECODER_AGGREGATIONS = ("per_shot_scores", "count_once")


def validate_decoder_aggregation(value: str) -> str:
    if value not in DECODER_AGGREGATIONS:
        choices = ", ".join(DECODER_AGGREGATIONS)
        raise ValueError(f"decoder_aggregation must be one of: {choices}")
    return value
