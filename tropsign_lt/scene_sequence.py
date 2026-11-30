"""Full-scene image-sequence adapter for the PyTorch TropSign demo.

The loader accepts an image-only sequence (useful for local KITTI odometry
smoke tests) and BDD100K/COCO-style JSON annotations.  It maps traffic-sign
boxes, pedestrians, vehicles, and road-block objects into the common tensor
contract.  Missing fine sign classes, masks, and TTC labels remain invalid
instead of being fabricated.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".webp"}
SCENE_ROLES = ("pedestrian", "vehicle", "road_block")


@dataclass(frozen=True)
class SceneObject:
    category: str
    role: str
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int | None = None
    polygon: Tuple[Tuple[float, float], ...] | None = None

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class SceneFrame:
    path: Path
    sequence_id: str
    frame_index: int
    objects: Tuple[SceneObject, ...]


def _frame_index(name: str, fallback: int) -> int:
    matches = re.findall(r"\d+", Path(name).stem)
    return int(matches[-1]) if matches else fallback


def _sequence_id(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    if len(relative.parts) > 1:
        return "/".join(relative.parts[:-1])
    return root.name


def _image_lookup(root: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            relative = path.relative_to(root).as_posix()
            lookup[relative] = path
            lookup[path.name] = path
    return lookup


def _resolve_image(name: str, lookup: Mapping[str, Path]) -> Path:
    normalised = str(name).replace("\\", "/").lstrip("./")
    if normalised in lookup:
        return lookup[normalised]
    basename = Path(normalised).name
    if basename in lookup:
        return lookup[basename]
    raise FileNotFoundError(f"scene annotation references image {name!r}, but it was not found")


def _role(category: str) -> str | None:
    value = category.lower().replace("_", " ").replace("-", " ")
    if "sign" in value:
        return "sign"
    if any(token in value for token in ("person", "pedestrian", "rider")):
        return "pedestrian"
    if any(token in value for token in ("car", "truck", "bus", "vehicle", "motorcycle", "motorbike", "bike", "cyclist")):
        return "vehicle"
    if any(token in value for token in ("cone", "barrier", "construction", "road block", "obstacle")):
        return "road_block"
    return None


def _polygon(raw: Any) -> Tuple[Tuple[float, float], ...] | None:
    if isinstance(raw, Mapping):
        raw = raw.get("vertices") or raw.get("points")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    points: List[Tuple[float, float]] = []
    for point in raw:
        if isinstance(point, Sequence) and len(point) >= 2:
            points.append((float(point[0]), float(point[1])))
        elif isinstance(point, Mapping) and "x" in point and "y" in point:
            points.append((float(point["x"]), float(point["y"])))
    return tuple(points) if len(points) >= 3 else None


def _box(raw: Mapping[str, Any], *, coco_xywh: bool = False) -> Tuple[float, float, float, float] | None:
    value = raw.get("box2d") or raw.get("bbox")
    if isinstance(value, Mapping):
        x1 = value.get("x1", value.get("left", value.get("x")))
        y1 = value.get("y1", value.get("top", value.get("y")))
        x2 = value.get("x2", value.get("right"))
        y2 = value.get("y2", value.get("bottom"))
        if x2 is None and value.get("w") is not None:
            x2 = float(x1) + float(value["w"])
        if y2 is None and value.get("h") is not None:
            y2 = float(y1) + float(value["h"])
    elif isinstance(value, Sequence) and len(value) >= 4:
        x1, y1, third, fourth = map(float, value[:4])
        if coco_xywh:
            x2, y2 = x1 + third, y1 + fourth
        else:
            x2, y2 = third, fourth
    else:
        return None
    if None in (x1, y1, x2, y2):
        return None
    return float(x1), float(y1), float(x2), float(y2)


def _normalise_object(raw: Mapping[str, Any], category_names: Mapping[int, str] | None = None, *, coco: bool = False) -> SceneObject | None:
    category_value = raw.get("category", raw.get("category_name", ""))
    if isinstance(category_value, int) and category_names is not None:
        category = category_names.get(category_value, str(category_value))
    else:
        category = str(category_value)
    role = _role(category)
    box = _box(raw, coco_xywh=coco)
    if role is None or box is None:
        return None
    polygon = _polygon(raw.get("poly2d") or raw.get("polygon") or raw.get("segmentation"))
    class_value = raw.get("class_id", raw.get("classId"))
    class_id = int(class_value) if class_value is not None else None
    return SceneObject(category, role, *box, class_id=class_id, polygon=polygon)


def _bdd_frames(root: Path, labels_path: Path, lookup: Mapping[str, Path]) -> List[SceneFrame]:
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
        data = data.get("frames") or data.get("labels") or []
    if not isinstance(data, list):
        raise ValueError(f"unsupported BDD-style label structure in {labels_path}")
    frames: List[SceneFrame] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name") or entry.get("file_name") or entry.get("filename")
        if not name:
            continue
        path = _resolve_image(str(name), lookup)
        objects = tuple(
            obj
            for raw in (entry.get("labels") or entry.get("objects") or [])
            if isinstance(raw, Mapping)
            for obj in [_normalise_object(raw)]
            if obj is not None
        )
        sequence = str(entry.get("sequence_id") or entry.get("videoName") or str(name).split("-")[0])
        frame_number = int(entry.get("frameIndex", entry.get("frame_id", _frame_index(str(name), index))))
        frames.append(SceneFrame(path, sequence, frame_number, objects))
    return sorted(frames, key=lambda frame: (frame.sequence_id, frame.frame_index, str(frame.path)))


def _coco_frames(root: Path, labels_path: Path, lookup: Mapping[str, Path]) -> List[SceneFrame]:
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    categories = {int(item["id"]): str(item["name"]) for item in data.get("categories", [])}
    annotations: Dict[int, List[Mapping[str, Any]]] = {}
    for annotation in data.get("annotations", []):
        annotations.setdefault(int(annotation["image_id"]), []).append(annotation)
    frames: List[SceneFrame] = []
    for index, image in enumerate(data.get("images", [])):
        image_id = int(image["id"])
        name = image.get("file_name") or image.get("name")
        if not name:
            continue
        path = _resolve_image(str(name), lookup)
        objects = tuple(
            obj
            for raw in annotations.get(image_id, [])
            for obj in [_normalise_object({**raw, "category": raw.get("category_id")}, categories, coco=True)]
            if obj is not None
        )
        sequence_value = image.get("sequence_id") or image.get("video_id")
        if not sequence_value:
            sequence_value = str(name).split("/")[-2] if "/" in str(name) else Path(str(name)).stem.split("-")[0]
        sequence = str(sequence_value)
        frame_number = int(image.get("frame_id", image.get("frameIndex", _frame_index(str(name), index))))
        frames.append(SceneFrame(path, sequence, frame_number, objects))
    return sorted(frames, key=lambda frame: (frame.sequence_id, frame.frame_index, str(frame.path)))


def discover_scene_frames(root: str | Path, labels: str | Path | None = None) -> List[SceneFrame]:
    """Discover image-only, BDD100K-style, or COCO-style scene frames."""

    root = Path(root)
    lookup = _image_lookup(root)
    if not lookup:
        raise FileNotFoundError(f"no scene images found below {root}")
    if labels is not None:
        labels_path = Path(labels)
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and "images" in data and "annotations" in data:
            frames = _coco_frames(root, labels_path, lookup)
        else:
            frames = _bdd_frames(root, labels_path, lookup)
        if not frames:
            raise ValueError(f"no annotated scene frames were resolved from {labels_path}")
        return frames

    frames = []
    for index, path in enumerate(sorted(set(lookup.values()), key=str)):
        frames.append(SceneFrame(path, _sequence_id(path, root), _frame_index(path.name, index), tuple()))
    return sorted(frames, key=lambda frame: (frame.sequence_id, frame.frame_index, str(frame.path)))


def split_scene_sequences(frames: Sequence[SceneFrame], *, val_fraction: float = 0.2, seed: int = 7) -> Tuple[List[str], List[str]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    sequence_ids = sorted({frame.sequence_id for frame in frames})
    if len(sequence_ids) < 2:
        return sequence_ids, sequence_ids
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(sequence_ids), generator=generator).tolist()
    shuffled = [sequence_ids[index] for index in order]
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])


def _image_tensor(image: Image.Image) -> Tensor:
    image = image.convert("RGB")
    raw = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return raw.reshape(image.height, image.width, 3).permute(2, 0, 1).contiguous().float().div(255.0)


def _resize_tensor(image: Image.Image, height: int, width: int, *, nearest: bool = False) -> Tensor:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return _image_tensor(image.resize((width, height), resample))


class SceneSequenceDataset(Dataset):
    """Map scene windows and optional actor/sign annotations to model tensors."""

    def __init__(
        self,
        frames: Sequence[SceneFrame],
        sequence_ids: Sequence[str],
        *,
        window: int = 8,
        stride: int = 4,
        height: int = 64,
        width: int = 96,
        roi_size: int = 32,
        max_sequences: int | None = None,
        selection_seed: int = 0,
        annotations_available: bool = False,
        weak_risk: bool = False,
    ) -> None:
        self.window = window
        self.height = height
        self.width = width
        self.roi_size = roi_size
        self.annotations_available = annotations_available
        self.weak_risk = weak_risk
        by_sequence: Dict[str, List[SceneFrame]] = {}
        for frame in frames:
            if frame.sequence_id in sequence_ids:
                by_sequence.setdefault(frame.sequence_id, []).append(frame)
        self.windows: List[List[SceneFrame]] = []
        for sequence_id in sorted(by_sequence):
            ordered = sorted(by_sequence[sequence_id], key=lambda frame: (frame.frame_index, str(frame.path)))
            if len(ordered) < window:
                continue
            starts = list(range(0, len(ordered) - window + 1, stride))
            final_start = len(ordered) - window
            if final_start not in starts:
                starts.append(final_start)
            self.windows.extend(ordered[start : start + window] for start in sorted(set(starts)))
        if max_sequences is not None:
            if max_sequences <= 0:
                raise ValueError("max_sequences must be positive")
            if max_sequences < len(self.windows):
                generator = torch.Generator().manual_seed(selection_seed)
                order = torch.randperm(len(self.windows), generator=generator)[:max_sequences].tolist()
                self.windows = [self.windows[index] for index in sorted(order)]
        if not self.windows:
            raise ValueError("selected scene sequences contain no complete windows")

    def __len__(self) -> int:
        return len(self.windows)

    @staticmethod
    def _choose_sign(objects: Sequence[SceneObject]) -> SceneObject | None:
        signs = [obj for obj in objects if obj.role == "sign"]
        return max(signs, key=lambda obj: obj.area, default=None)

    @staticmethod
    def _motion(objects: Sequence[SceneObject], image_width: int, image_height: int, previous_area: float) -> Tuple[Tensor, Tensor, float]:
        actors = [obj for obj in objects if obj.role in SCENE_ROLES]
        counts = torch.tensor(
            [sum(obj.role == role for obj in actors) for role in SCENE_ROLES], dtype=torch.float32
        )
        if not actors:
            return torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=torch.float32), counts, previous_area
        actor = max(actors, key=lambda obj: obj.area)
        area = min(1.0, actor.area / max(1.0, image_width * image_height))
        center_x = ((actor.x1 + actor.x2) / 2.0) / max(1, image_width)
        actor_width = max(1.0, actor.x2 - actor.x1)
        lane_left, lane_right = 0.35 * image_width, 0.65 * image_width
        overlap = max(0.0, min(actor.x2, lane_right) - max(actor.x1, lane_left)) / actor_width
        return torch.tensor((1.0 - area, center_x - 0.5, area - previous_area, overlap), dtype=torch.float32), counts, area

    @staticmethod
    def _weak_risk(objects: Sequence[SceneObject], image_width: int, image_height: int) -> Tuple[int, float]:
        """Derive a geometry-only risk label; this is intentionally not TTC ground truth."""

        best_score = 0.0
        for actor in objects:
            if actor.role not in SCENE_ROLES:
                continue
            actor_width = max(1.0, actor.x2 - actor.x1)
            lane_left, lane_right = 0.35 * image_width, 0.65 * image_width
            overlap = max(0.0, min(actor.x2, lane_right) - max(actor.x1, lane_left)) / actor_width
            area_ratio = actor.area / max(1.0, image_width * image_height)
            size_score = min(1.0, area_ratio**0.5 * 8.0)
            category_bonus = 0.10 if actor.role == "pedestrian" else 0.05 if actor.role == "road_block" else 0.0
            best_score = max(best_score, min(1.0, 0.55 * overlap + 0.35 * size_score + category_bonus))
        if best_score >= 0.55:
            return 2, max(1.0, 4.0 * (1.0 - best_score))
        if best_score > 0.0:
            return 1, max(2.0, 6.0 * (1.0 - best_score))
        return 0, 8.0

    def _load_roi(self, image: Image.Image, sign: SceneObject | None) -> Tuple[Tensor, Tensor, Tensor, float]:
        image = image.convert("RGB")
        image_width, image_height = image.size
        if sign is None:
            return _resize_tensor(image, self.roi_size, self.roi_size), torch.zeros((1, self.roi_size, self.roi_size)), torch.zeros(4), 0.0

        margin = 0.25 * max(sign.x2 - sign.x1, sign.y2 - sign.y1, 2.0)
        x0 = max(0.0, sign.x1 - margin)
        y0 = max(0.0, sign.y1 - margin)
        x1 = min(float(image_width), sign.x2 + margin)
        y1 = min(float(image_height), sign.y2 + margin)
        if x1 <= x0 or y1 <= y0:
            return _resize_tensor(image, self.roi_size, self.roi_size), torch.zeros((1, self.roi_size, self.roi_size)), torch.zeros(4), 0.0
        crop = image.crop((int(x0), int(y0), int(x1), int(y1)))
        roi = _resize_tensor(crop, self.roi_size, self.roi_size)
        mask = torch.zeros((self.roi_size, self.roi_size), dtype=torch.float32)
        mask_valid = 0.0
        if sign.polygon is not None:
            polygon = [(px - x0, py - y0) for px, py in sign.polygon]
            mask_image = Image.new("L", crop.size, 0)
            ImageDraw.Draw(mask_image).polygon(polygon, fill=255)
            mask = _resize_tensor(mask_image, self.roi_size, self.roi_size, nearest=True)[0]
            mask_valid = 1.0
        bbox = torch.tensor(
            (
                ((sign.x1 + sign.x2) / 2.0) / max(1, image_width),
                ((sign.y1 + sign.y2) / 2.0) / max(1, image_height),
                max(0.0, sign.x2 - sign.x1) / max(1, image_width),
                max(0.0, sign.y2 - sign.y1) / max(1, image_height),
            ),
            dtype=torch.float32,
        )
        return roi, mask.unsqueeze(0), bbox, mask_valid

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        frames = self.windows[index]
        images: List[Image.Image] = []
        wide: List[Tensor] = []
        motions: List[Tensor] = []
        actor_counts: List[Tensor] = []
        previous_area = 0.0
        for frame in frames:
            image = Image.open(frame.path).convert("RGB")
            images.append(image)
            wide.append(_resize_tensor(image, self.height, self.width))
            motion, counts, previous_area = self._motion(frame.objects, image.width, image.height, previous_area)
            motions.append(motion)
            actor_counts.append(counts)

        sign = self._choose_sign(frames[-1].objects)
        cam_b, sign_mask, sign_bbox, mask_valid = self._load_roi(images[-1], sign)
        sign_present = float(sign is not None)
        class_valid = float(sign is not None and sign.class_id is not None and 0 <= sign.class_id < 4)
        sign_class = int(sign.class_id) if class_valid else 0
        actor_presence = torch.zeros((3,), dtype=torch.float32)
        actor_bbox = torch.zeros((3, 4), dtype=torch.float32)
        actor_box_valid = torch.zeros((3,), dtype=torch.float32)
        for role_index, role in enumerate(SCENE_ROLES):
            actor = max((obj for obj in frames[-1].objects if obj.role == role), key=lambda obj: obj.area, default=None)
            if actor is not None:
                actor_presence[role_index] = 1.0
                actor_box_valid[role_index] = 1.0
                actor_bbox[role_index] = torch.tensor(
                    (
                        ((actor.x1 + actor.x2) / 2.0) / max(1, images[-1].width),
                        ((actor.y1 + actor.y2) / 2.0) / max(1, images[-1].height),
                        max(0.0, actor.x2 - actor.x1) / max(1, images[-1].width),
                        max(0.0, actor.y2 - actor.y1) / max(1, images[-1].height),
                    ),
                    dtype=torch.float32,
                )
        if self.weak_risk and self.annotations_available:
            risk_class, ttc = self._weak_risk(frames[-1].objects, images[-1].width, images[-1].height)
            risk_valid = 1.0
        else:
            risk_class, ttc, risk_valid = 0, 0.0, 0.0
        return {
            "wide": torch.stack(wide),
            "cam_b": cam_b,
            "sign_objectness": torch.tensor(sign_present, dtype=torch.float32),
            "sign_valid": torch.tensor(sign_present, dtype=torch.float32),
            "sign_class": torch.tensor(sign_class, dtype=torch.long),
            "sign_class_valid": torch.tensor(class_valid, dtype=torch.float32),
            "sign_bbox": sign_bbox,
            "sign_mask": sign_mask,
            "mask_valid": torch.tensor(mask_valid, dtype=torch.float32),
            "risk_class": torch.tensor(risk_class, dtype=torch.long),
            "risk_valid": torch.tensor(risk_valid, dtype=torch.float32),
            "ttc": torch.tensor(ttc, dtype=torch.float32),
            "motion": torch.stack(motions),
            "actor_counts": torch.stack(actor_counts),
            "actor_presence": actor_presence,
            "actor_bbox": actor_bbox,
            "actor_valid": torch.tensor(float(self.annotations_available), dtype=torch.float32),
            "actor_box_valid": actor_box_valid if self.annotations_available else torch.zeros((3,), dtype=torch.float32),
            "scenario_id": torch.tensor(0, dtype=torch.long),
        }


def build_scene_sequence_datasets(
    root: str | Path,
    *,
    labels: str | Path | None = None,
    window: int = 8,
    stride: int = 4,
    val_fraction: float = 0.2,
    seed: int = 7,
    height: int = 64,
    width: int = 96,
    roi_size: int = 32,
    max_train_sequences: int | None = None,
    max_val_sequences: int | None = None,
    weak_risk: bool = False,
) -> Tuple[SceneSequenceDataset, SceneSequenceDataset, Dict[str, Any]]:
    frames = discover_scene_frames(root, labels)
    train_ids, val_ids = split_scene_sequences(frames, val_fraction=val_fraction, seed=seed)
    train = SceneSequenceDataset(
        frames,
        train_ids,
        window=window,
        stride=stride,
        height=height,
        width=width,
        roi_size=roi_size,
        max_sequences=max_train_sequences,
        selection_seed=seed + 31,
        annotations_available=labels is not None,
        weak_risk=weak_risk,
    )
    val = SceneSequenceDataset(
        frames,
        val_ids,
        window=window,
        stride=stride,
        height=height,
        width=width,
        roi_size=roi_size,
        max_sequences=max_val_sequences,
        selection_seed=seed + 37,
        annotations_available=labels is not None,
        weak_risk=weak_risk,
    )
    annotated_objects = sum(len(frame.objects) for frame in frames)
    metadata: Dict[str, Any] = {
        "frames": len(frames),
        "sequences": len({frame.sequence_id for frame in frames}),
        "train_sequences": len(train_ids),
        "val_sequences": len(val_ids),
        "train_windows": len(train),
        "val_windows": len(val),
        "annotated_objects": annotated_objects,
        "labels": str(labels) if labels is not None else None,
        "risk_labels": bool(weak_risk and labels is not None),
        "risk_label_source": "weak_geometry" if weak_risk and labels is not None else None,
        "ttc_labels": False,
        "mask_labels": any(obj.polygon is not None for frame in frames for obj in frame.objects),
        "actor_labels": labels is not None,
    }
    return train, val, metadata
