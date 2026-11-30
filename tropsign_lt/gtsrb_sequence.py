"""Track-level GTSRB adapter for the pure-PyTorch TropSign demo.

GTSRB is sign-centric rather than a full driving-scene dataset, but its
training archive contains consecutive frames, class labels, and sign ROI
boxes.  This adapter uses those annotations without pretending they provide
pedestrian, vehicle, road-obstacle, segmentation, or TTC labels.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class GTSRBRecord:
    path: Path
    class_id: int
    track_id: str
    frame_id: int
    width: int
    height: int
    x1: int
    y1: int
    x2: int
    y2: int


def _find_training_dir(root: Path) -> Path:
    candidates = (
        root / "GTSRB" / "Final_Training" / "Images",
        root / "gtsrb" / "GTSRB" / "Training",
        root / "GTSRB" / "Training",
        root,
    )
    for candidate in candidates:
        if candidate.is_dir() and any(path.is_dir() for path in candidate.iterdir()):
            return candidate
    raise FileNotFoundError(
        f"could not find a GTSRB training directory below {root}; expected "
        "GTSRB/Final_Training/Images or gtsrb/GTSRB/Training"
    )


def _track_and_frame(filename: str) -> Tuple[str, int]:
    parts = Path(filename).stem.split("_")
    if len(parts) < 2:
        return Path(filename).stem, 0
    try:
        frame_id = int(parts[-1])
    except ValueError:
        frame_id = 0
    return "_".join(parts[:-1]), frame_id


def read_gtsrb_tracks(root: str | Path) -> Dict[Tuple[int, str], List[GTSRBRecord]]:
    """Read GTSRB CSV ROI annotations grouped by class and video track."""

    training_dir = _find_training_dir(Path(root))
    tracks: Dict[Tuple[int, str], List[GTSRBRecord]] = {}
    class_dirs = sorted(path for path in training_dir.iterdir() if path.is_dir() and path.name.isdigit())
    if not class_dirs:
        raise FileNotFoundError(f"no numeric GTSRB class directories found below {training_dir}")

    for class_dir in class_dirs:
        csv_path = class_dir / f"GT-{class_dir.name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"missing annotation file: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter=";"):
                filename = row["Filename"]
                path = class_dir / filename
                if not path.is_file():
                    raise FileNotFoundError(f"annotation points to missing image: {path}")
                track_id, frame_id = _track_and_frame(filename)
                record = GTSRBRecord(
                    path=path,
                    class_id=int(row["ClassId"]),
                    track_id=track_id,
                    frame_id=frame_id,
                    width=int(row["Width"]),
                    height=int(row["Height"]),
                    x1=int(row["Roi.X1"]),
                    y1=int(row["Roi.Y1"]),
                    x2=int(row["Roi.X2"]),
                    y2=int(row["Roi.Y2"]),
                )
                tracks.setdefault((record.class_id, record.track_id), []).append(record)

    for records in tracks.values():
        records.sort(key=lambda record: record.frame_id)
    return tracks


def split_gtsrb_tracks(
    tracks: Dict[Tuple[int, str], List[GTSRBRecord]],
    *,
    val_fraction: float = 0.2,
    seed: int = 7,
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Split by track, not by frame, to prevent temporal leakage."""

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    by_class: Dict[int, List[Tuple[int, str]]] = {}
    for key in tracks:
        by_class.setdefault(key[0], []).append(key)

    generator = torch.Generator().manual_seed(seed)
    train_keys: List[Tuple[int, str]] = []
    val_keys: List[Tuple[int, str]] = []
    for class_id, keys in sorted(by_class.items()):
        order = torch.randperm(len(keys), generator=generator).tolist()
        shuffled = [keys[index] for index in order]
        n_val = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
        val_keys.extend(shuffled[:n_val])
        train_keys.extend(shuffled[n_val:])
    return sorted(train_keys), sorted(val_keys)


def _image_tensor(image: Image.Image) -> Tensor:
    image = image.convert("RGB")
    raw = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return raw.reshape(image.height, image.width, 3).permute(2, 0, 1).contiguous().float().div(255.0)


def _resize_image(image: Image.Image, height: int, width: int) -> Tensor:
    return _image_tensor(image.resize((width, height), Image.Resampling.BILINEAR))


class GTSRBSequenceDataset(Dataset):
    """Real GTSRB sign tracks mapped to the demo tensor contract.

    ``wide`` is a resized sign-centric frame because GTSRB has no full road
    image.  ``cam_b`` is an ROI crop from the final frame.  ``mask_valid`` and
    ``risk_valid`` are zero: GTSRB supplies boxes/classes but no pixel masks or
    obstacle-risk labels.
    """

    def __init__(
        self,
        tracks: Dict[Tuple[int, str], List[GTSRBRecord]],
        track_keys: Sequence[Tuple[int, str]],
        *,
        window: int = 8,
        stride: int = 4,
        height: int = 64,
        width: int = 96,
        roi_size: int = 32,
        max_sequences: int | None = None,
        selection_seed: int = 0,
    ) -> None:
        if window <= 0 or stride <= 0:
            raise ValueError("window and stride must be positive")
        self.tracks = tracks
        self.track_keys = list(track_keys)
        self.window = window
        self.height = height
        self.width = width
        self.roi_size = roi_size
        self.windows: List[List[GTSRBRecord]] = []
        for key in self.track_keys:
            records = tracks[key]
            if len(records) < window:
                continue
            starts = list(range(0, len(records) - window + 1, stride))
            final_start = len(records) - window
            if final_start not in starts:
                starts.append(final_start)
            self.windows.extend(records[start : start + window] for start in sorted(set(starts)))
        if max_sequences is not None:
            if max_sequences <= 0:
                raise ValueError("max_sequences must be positive")
            if max_sequences < len(self.windows):
                generator = torch.Generator().manual_seed(selection_seed)
                order = torch.randperm(len(self.windows), generator=generator)[:max_sequences].tolist()
                self.windows = [self.windows[index] for index in sorted(order)]
        if not self.windows:
            raise ValueError("the selected GTSRB tracks contain no complete windows")

    def __len__(self) -> int:
        return len(self.windows)

    @staticmethod
    def _bbox(record: GTSRBRecord) -> Tensor:
        x1, y1 = max(0, record.x1), max(0, record.y1)
        x2 = min(record.width - 1, max(x1, record.x2))
        y2 = min(record.height - 1, max(y1, record.y2))
        return torch.tensor(
            (
                ((x1 + x2) / 2.0) / record.width,
                ((y1 + y2) / 2.0) / record.height,
                (x2 - x1 + 1) / record.width,
                (y2 - y1 + 1) / record.height,
            ),
            dtype=torch.float32,
        )

    def _load_wide(self, record: GTSRBRecord) -> Tensor:
        with Image.open(record.path) as image:
            return _resize_image(image, self.height, self.width)

    def _load_roi(self, record: GTSRBRecord) -> Tuple[Tensor, Tensor]:
        with Image.open(record.path) as image:
            image = image.convert("RGB")
            margin = max(1.0, 0.25 * max(record.x2 - record.x1 + 1, record.y2 - record.y1 + 1))
            x0 = max(0, int(record.x1 - margin))
            y0 = max(0, int(record.y1 - margin))
            x1 = min(record.width, int(record.x2 + margin + 1))
            y1 = min(record.height, int(record.y2 + margin + 1))
            if x1 <= x0 or y1 <= y0:
                x0, y0, x1, y1 = 0, 0, record.width, record.height
            crop = image.crop((x0, y0, x1, y1))
            roi = _resize_image(crop, self.roi_size, self.roi_size)

        mask = torch.zeros((self.roi_size, self.roi_size), dtype=torch.float32)
        mask_x0 = int(round((record.x1 - x0) / max(1, x1 - x0) * self.roi_size))
        mask_y0 = int(round((record.y1 - y0) / max(1, y1 - y0) * self.roi_size))
        mask_x1 = int(round((record.x2 + 1 - x0) / max(1, x1 - x0) * self.roi_size))
        mask_y1 = int(round((record.y2 + 1 - y0) / max(1, y1 - y0) * self.roi_size))
        mask[ max(0, mask_y0) : min(self.roi_size, mask_y1), max(0, mask_x0) : min(self.roi_size, mask_x1)] = 1.0
        return roi, mask.unsqueeze(0)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        records = self.windows[index]
        wide = torch.stack([self._load_wide(record) for record in records], dim=0)
        cam_b, sign_mask = self._load_roi(records[-1])
        bbox = self._bbox(records[-1])
        return {
            "wide": wide,
            "cam_b": cam_b,
            "sign_objectness": torch.tensor(1.0, dtype=torch.float32),
            "sign_valid": torch.tensor(1.0, dtype=torch.float32),
            "sign_class": torch.tensor(records[-1].class_id, dtype=torch.long),
            "sign_class_valid": torch.tensor(1.0, dtype=torch.float32),
            "sign_bbox": bbox,
            "sign_mask": sign_mask,
            "mask_valid": torch.tensor(0.0, dtype=torch.float32),
            "risk_class": torch.tensor(0, dtype=torch.long),
            "risk_valid": torch.tensor(0.0, dtype=torch.float32),
            "ttc": torch.tensor(0.0, dtype=torch.float32),
            "motion": torch.zeros((self.window, 4), dtype=torch.float32),
            "actor_presence": torch.zeros((3,), dtype=torch.float32),
            "actor_bbox": torch.zeros((3, 4), dtype=torch.float32),
            "actor_valid": torch.tensor(0.0, dtype=torch.float32),
            "actor_box_valid": torch.zeros((3,), dtype=torch.float32),
            "scenario_id": torch.tensor(0, dtype=torch.long),
        }


def build_gtsrb_sequence_datasets(
    root: str | Path,
    *,
    window: int = 8,
    stride: int = 4,
    val_fraction: float = 0.2,
    seed: int = 7,
    height: int = 64,
    width: int = 96,
    roi_size: int = 32,
    max_train_sequences: int | None = None,
    max_val_sequences: int | None = None,
) -> Tuple[GTSRBSequenceDataset, GTSRBSequenceDataset, Dict[str, int]]:
    tracks = read_gtsrb_tracks(root)
    train_keys, val_keys = split_gtsrb_tracks(tracks, val_fraction=val_fraction, seed=seed)
    train = GTSRBSequenceDataset(
        tracks,
        train_keys,
        window=window,
        stride=stride,
        height=height,
        width=width,
        roi_size=roi_size,
        max_sequences=max_train_sequences,
        selection_seed=seed + 17,
    )
    val = GTSRBSequenceDataset(
        tracks,
        val_keys,
        window=window,
        stride=stride,
        height=height,
        width=width,
        roi_size=roi_size,
        max_sequences=max_val_sequences,
        selection_seed=seed + 19,
    )
    classes = len({key[0] for key in tracks})
    metadata = {
        "tracks": len(tracks),
        "train_tracks": len(train_keys),
        "val_tracks": len(val_keys),
        "train_sequences": len(train),
        "val_sequences": len(val),
        "classes": classes,
    }
    return train, val, metadata
