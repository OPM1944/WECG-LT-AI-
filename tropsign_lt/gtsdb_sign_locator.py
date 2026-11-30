"""GTSDB adapter for the class-agnostic SignScout-LT localiser.

The official ``FullIJCNN2013`` package contains 900 full road scenes and one
``gt.txt`` row per sign.  Its class IDs are the same 0--42 semantic IDs used by
GTSRB, but this adapter deliberately collapses them to one foreground class for
the locator.  The original class IDs remain attached to the records for
downstream recognition and contract audits.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .tt100k_object_roi import _split_internal_val
from .tt100k_sequence import TT100KImage, TT100KObject
from .tt100k_sign_locator import (
    TT100KSignLocatorDataset,
    _limit_image_indices,
)


GTSDB_CLASS_NAMES: tuple[str, ...] = (
    "speed limit 20",
    "speed limit 30",
    "speed limit 50",
    "speed limit 60",
    "speed limit 70",
    "speed limit 80",
    "restriction ends 80",
    "speed limit 100",
    "speed limit 120",
    "no overtaking",
    "no overtaking trucks",
    "priority at next intersection",
    "priority road",
    "give way",
    "stop",
    "no traffic both ways",
    "no trucks",
    "no entry",
    "danger",
    "bend left",
    "bend right",
    "bend",
    "uneven road",
    "slippery road",
    "road narrows",
    "construction",
    "traffic signal",
    "pedestrian crossing",
    "school crossing",
    "cycles crossing",
    "snow",
    "animals",
    "restriction ends",
    "go right",
    "go left",
    "go straight",
    "go right or straight",
    "go left or straight",
    "keep right",
    "keep left",
    "roundabout",
    "restriction ends overtaking",
    "restriction ends overtaking trucks",
)


@dataclass(frozen=True)
class GTSDBSignLocatorDatasets:
    train: TT100KSignLocatorDataset
    val: TT100KSignLocatorDataset
    test: TT100KSignLocatorDataset
    metadata: dict[str, Any]


def _resolve_root(root: str | Path) -> Path:
    root = Path(root)
    direct = root / "gt.txt"
    nested = root / "FullIJCNN2013" / "gt.txt"
    if direct.is_file():
        return root
    if nested.is_file():
        return nested.parent
    raise FileNotFoundError(f"could not find GTSDB gt.txt below {root}")


def read_gtsdb_images(
    root: str | Path,
    annotations: str | Path | None = None,
) -> tuple[list[TT100KImage], tuple[str, ...]]:
    """Read all 900 official scenes, including images without relevant signs."""

    resolved_root = _resolve_root(root)
    annotation_path = Path(annotations) if annotations is not None else resolved_root / "gt.txt"
    if not annotation_path.is_absolute() and not annotation_path.is_file():
        annotation_path = resolved_root / annotation_path
    if not annotation_path.is_file():
        raise FileNotFoundError(f"missing GTSDB annotations: {annotation_path}")

    grouped: dict[str, list[TT100KObject]] = defaultdict(list)
    for line_number, raw_line in enumerate(annotation_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split(";")
        if len(fields) != 6:
            raise ValueError(f"invalid GTSDB row {line_number}: expected six fields")
        filename = fields[0]
        try:
            x1, y1, x2, y2, class_id = (int(value) for value in fields[1:])
        except ValueError as exc:
            raise ValueError(f"invalid integer in GTSDB row {line_number}") from exc
        if not 0 <= class_id < len(GTSDB_CLASS_NAMES):
            raise ValueError(f"GTSDB row {line_number} has class ID {class_id} outside 0--42")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"GTSDB row {line_number} has a non-positive box")
        grouped[filename].append(
            TT100KObject(
                category=GTSDB_CLASS_NAMES[class_id],
                class_id=class_id,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
            )
        )

    image_paths = sorted(resolved_root.glob("[0-9][0-9][0-9][0-9][0-9].ppm"))
    if len(image_paths) != 900:
        raise ValueError(f"expected 900 GTSDB full-scene images, found {len(image_paths)}")
    images = [
        TT100KImage(
            image_id=path.stem,
            path=path,
            objects=tuple(grouped.get(path.name, ())),
        )
        for path in image_paths
    ]
    annotated_files = set(grouped)
    image_files = {path.name for path in image_paths}
    missing = sorted(annotated_files - image_files)
    if missing:
        raise FileNotFoundError(f"GTSDB annotations reference missing images: {missing[:5]}")
    return images, GTSDB_CLASS_NAMES


def _class_counts(images: Sequence[TT100KImage], indices: Sequence[int]) -> dict[str, int]:
    values = Counter(obj.class_id for index in indices for obj in images[index].objects)
    return {str(class_id): int(values.get(class_id, 0)) for class_id in range(len(GTSDB_CLASS_NAMES))}


def build_gtsdb_sign_locator_datasets(
    root: str | Path,
    *,
    annotations: str | Path | None = None,
    input_size: int = 512,
    output_stride: int = 4,
    val_fraction: float = 0.10,
    seed: int = 7,
    max_objects: int = 8,
    max_train_images: int | None = None,
    max_val_images: int | None = None,
    max_test_images: int | None = None,
    view_mode: str = "global",
    tile_fraction: float = 0.60,
) -> GTSDBSignLocatorDatasets:
    """Build the historical 600/300 split with train-only internal validation."""

    images, categories = read_gtsdb_images(root, annotations)
    train_pool = [index for index, image in enumerate(images) if int(image.image_id) < 600]
    test_indices = [index for index, image in enumerate(images) if int(image.image_id) >= 600]
    if len(train_pool) != 600 or len(test_indices) != 300:
        raise ValueError("GTSDB official split must contain 600 train and 300 test scenes")
    train_indices, val_indices = _split_internal_val(train_pool, val_fraction=val_fraction, seed=seed)
    train_indices = _limit_image_indices(train_indices, max_train_images, seed=seed + 301)
    val_indices = _limit_image_indices(val_indices, max_val_images, seed=seed + 302)
    test_indices = _limit_image_indices(test_indices, max_test_images, seed=seed + 303)

    def object_count(indices: Sequence[int]) -> int:
        return sum(len(images[index].objects) for index in indices)

    common = {
        "images": images,
        "input_size": input_size,
        "output_stride": output_stride,
        "max_objects": max_objects,
        "view_mode": view_mode,
        "tile_fraction": tile_fraction,
    }
    metadata: dict[str, Any] = {
        "source": "gtsdb_fullijcnn2013_class_agnostic_full_image",
        "task": "full German road image -> one-class traffic-sign boxes -> GTSRB-compatible class ID",
        "split": "historical_600_300_with_internal_train_val",
        "official_test_split": True,
        "official_split_rule": "00000--00599 train pool; 00600--00899 test",
        "all_categories_collapsed_to_sign": True,
        "native_categories": len(categories),
        "native_category_names": list(categories),
        "gtsrb_class_id_compatible": True,
        "input_size": input_size,
        "output_stride": output_stride,
        "output_size": input_size // output_stride,
        "resize": "aspect_ratio_preserving_letterbox",
        "view_mode": view_mode,
        "tile_fraction": tile_fraction,
        "high_resolution_recovery": "inverse letterbox coordinates then crop original source pixels",
        "super_resolution": False,
        "train_pool_images": len(train_pool),
        "train_images": len(train_indices),
        "val_images": len(val_indices),
        "test_images": len(test_indices),
        "train_objects": object_count(train_indices),
        "val_objects": object_count(val_indices),
        "test_objects": object_count(test_indices),
        "train_class_counts": _class_counts(images, train_indices),
        "val_class_counts": _class_counts(images, val_indices),
        "test_class_counts": _class_counts(images, test_indices),
        "seed": seed,
        "val_fraction": val_fraction,
        "official_test_used_for_training": False,
    }
    return GTSDBSignLocatorDatasets(
        train=TT100KSignLocatorDataset(indices=train_indices, augment=True, **common),
        val=TT100KSignLocatorDataset(indices=val_indices, augment=False, **common),
        test=TT100KSignLocatorDataset(indices=test_indices, augment=False, **common),
        metadata=metadata,
    )

