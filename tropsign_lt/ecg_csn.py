"""Data contract for Chapman-Shaoxing/Ningbo single-lead AF screening.

The source database contains one ten-second 12-lead record per patient.  This
module freezes a single-lead deployment view without changing the physician
labels: AFIB is positive, every non-AF rhythm is a hard negative, and AFL-only
records remain a separately reportable negative subgroup.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .rhythm_tail import encode_dual_rail


AFIB_SNOMED = "164889003"
AFL_SNOMED = "164890007"
CHAPMAN_SHAOXING_MAX_RECORD_NUMBER = 10_646
EXPECTED_SAMPLE_RATE = 500
EXPECTED_SAMPLES = 5_000
KNOWN_REPAIRED_HEADERS = ("JS01052", "JS23074")
EXPECTED_LEADS = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)


@dataclass(frozen=True)
class WFDBSignalSpec:
    file_name: str
    fmt: str
    gain: float
    units: str
    baseline: float
    lead: str


@dataclass(frozen=True)
class ECGHeaderRecord:
    record_id: str
    header_path: Path
    waveform_path: Path
    source: str
    sample_rate: int
    sample_count: int
    signals: tuple[WFDBSignalSpec, ...]
    diagnoses: tuple[str, ...]
    age: float | None
    sex: str | None

    @property
    def leads(self) -> tuple[str, ...]:
        return tuple(signal.lead for signal in self.signals)

    @property
    def is_afib(self) -> bool:
        return AFIB_SNOMED in self.diagnoses

    @property
    def is_afl(self) -> bool:
        return AFL_SNOMED in self.diagnoses

    @property
    def is_afl_only(self) -> bool:
        return self.is_afl and not self.is_afib

    @property
    def binary_target(self) -> int:
        return int(self.is_afib)


@dataclass(frozen=True)
class CSNSplit:
    train: tuple[ECGHeaderRecord, ...]
    validation: tuple[ECGHeaderRecord, ...]
    test: tuple[ECGHeaderRecord, ...]

    def assert_disjoint(self) -> None:
        train_ids = {record.record_id for record in self.train}
        validation_ids = {record.record_id for record in self.validation}
        test_ids = {record.record_id for record in self.test}
        if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
            raise AssertionError("ECG split contains record leakage")
        if any(record.source != "ningbo" for record in (*self.train, *self.validation)):
            raise AssertionError("development records must come only from Ningbo")
        if any(record.source != "chapman_shaoxing" for record in self.test):
            raise AssertionError("frozen external test records must come only from Chapman-Shaoxing")


@dataclass(frozen=True)
class CSNPatientStratifiedSplit:
    """Within-hospital split used when label support makes source holdout invalid."""

    train: tuple[ECGHeaderRecord, ...]
    validation: tuple[ECGHeaderRecord, ...]
    test: tuple[ECGHeaderRecord, ...]
    negative_stress: tuple[ECGHeaderRecord, ...]

    def assert_disjoint(self) -> None:
        groups = [
            {record.record_id for record in records}
            for records in (self.train, self.validation, self.test, self.negative_stress)
        ]
        for left in range(len(groups)):
            for right in range(left + 1, len(groups)):
                if groups[left].intersection(groups[right]):
                    raise AssertionError("ECG patient split contains record leakage")
        primary = (*self.train, *self.validation, *self.test)
        if any(record.source != "chapman_shaoxing" for record in primary):
            raise AssertionError("primary AFIB split must use Chapman-Shaoxing records")
        if any(record.source != "ningbo" for record in self.negative_stress):
            raise AssertionError("negative stress set must use Ningbo records")
        if any(record.is_afib for record in self.negative_stress):
            raise AssertionError("Ningbo stress set is frozen as AFIB-negative only")


def parse_wfdb_header(path: str | Path) -> ECGHeaderRecord:
    header_path = Path(path)
    lines = [line.strip() for line in header_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"empty WFDB header: {header_path}")
    first = lines[0].split()
    if len(first) < 4:
        raise ValueError(f"malformed WFDB first line: {lines[0]!r}")
    record_id = first[0]
    if header_path.stem == "JS23074" and first[0] == "S23074":
        # A second official anomaly concatenates the record line and Lead-I
        # signal line, while dropping the leading J from the record ID.
        record_id = header_path.stem
        signal_count = 12
        sample_rate = EXPECTED_SAMPLE_RATE
        sample_count = EXPECTED_SAMPLES
        signal_lines = [" ".join(first[4:]), *lines[1:signal_count]]
        comments_start = signal_count
    elif record_id == "JS01052" and first[3].endswith("/mV"):
        # The official v1.0.0 file (whose SHA256 is verified) has its WFDB
        # record line overwritten by a malformed Lead-I line. The remaining
        # 11 signal lines, labels and MAT channel order are intact. Restore
        # this one documented anomaly instead of silently dropping a patient.
        signal_count = 12
        sample_rate = EXPECTED_SAMPLE_RATE
        sample_count = EXPECTED_SAMPLES
        repaired_lead_i = "JS01052.mat 16+24 1000/mV 16 0 15 31255 0 I"
        signal_lines = [repaired_lead_i, *lines[1:signal_count]]
        comments_start = signal_count
    else:
        signal_count = int(first[1])
        sample_rate = int(float(first[2].split("/")[0]))
        sample_count = int(first[3])
        if len(lines) < 1 + signal_count:
            raise ValueError(
                f"header declares {signal_count} signals but is truncated: {header_path}"
            )
        signal_lines = lines[1 : 1 + signal_count]
        comments_start = 1 + signal_count

    signals = tuple(_parse_signal_line(line) for line in signal_lines)
    comments: dict[str, str] = {}
    for line in lines[comments_start:]:
        if not line.startswith("#") or ":" not in line:
            continue
        key, value = line[1:].split(":", 1)
        comments[key.strip().lower()] = value.strip()
    diagnoses = tuple(
        item.strip() for item in comments.get("dx", "").split(",") if item.strip()
    )
    age = _parse_optional_age(comments.get("age"))
    sex = comments.get("sex") or None
    source = infer_csn_source(record_id, header_path)
    return ECGHeaderRecord(
        record_id=record_id,
        header_path=header_path,
        waveform_path=header_path.with_suffix(".mat"),
        source=source,
        sample_rate=sample_rate,
        sample_count=sample_count,
        signals=signals,
        diagnoses=diagnoses,
        age=age,
        sex=sex,
    )


def infer_csn_source(record_id: str, path: str | Path | None = None) -> str:
    path_parts = {part.lower().replace("-", "_") for part in Path(path).parts} if path else set()
    if path_parts.intersection({"ningbo", "ningbo_first_hospital"}):
        return "ningbo"
    if path_parts.intersection({"chapman", "shaoxing", "chapman_shaoxing"}):
        return "chapman_shaoxing"
    number = _record_number(record_id)
    return "chapman_shaoxing" if number <= CHAPMAN_SHAOXING_MAX_RECORD_NUMBER else "ningbo"


def discover_csn_headers(root: str | Path) -> tuple[Path, ...]:
    return tuple(sorted(Path(root).rglob("*.hea")))


def load_csn_headers(root: str | Path) -> tuple[ECGHeaderRecord, ...]:
    return tuple(parse_wfdb_header(path) for path in discover_csn_headers(root))


def make_hospital_disjoint_split(
    records: Iterable[ECGHeaderRecord],
    *,
    validation_fraction: float = 0.1,
    seed: int = 20260719,
) -> CSNSplit:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    ningbo = [record for record in records if record.source == "ningbo"]
    chapman = [record for record in records if record.source == "chapman_shaoxing"]
    threshold = int(round(validation_fraction * 10_000))
    train: list[ECGHeaderRecord] = []
    validation: list[ECGHeaderRecord] = []
    for record in sorted(ningbo, key=lambda item: item.record_id):
        digest = sha256(f"{seed}:{record.record_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % 10_000
        (validation if bucket < threshold else train).append(record)
    split = CSNSplit(tuple(train), tuple(validation), tuple(sorted(chapman, key=lambda x: x.record_id)))
    split.assert_disjoint()
    return split


def make_chapman_afib_patient_split(
    records: Iterable[ECGHeaderRecord],
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 20260719,
) -> CSNPatientStratifiedSplit:
    """Create an exact target-stratified split without crossing patient records.

    The public database has one ten-second record per patient. AFIB labels occur
    only in the Chapman-Shaoxing source, so a hospital-disjoint AFIB sensitivity
    benchmark is mathematically undefined. This fallback keeps AFIB semantics
    intact and reserves Ningbo solely as a specificity/AFL stress population.
    """

    if validation_fraction <= 0.0 or test_fraction <= 0.0:
        raise ValueError("validation and test fractions must be positive")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation and test fractions must sum to less than one")
    chapman = [record for record in records if record.source == "chapman_shaoxing"]
    stress = tuple(
        sorted(
            (record for record in records if record.source == "ningbo"),
            key=lambda record: record.record_id,
        )
    )
    train: list[ECGHeaderRecord] = []
    validation: list[ECGHeaderRecord] = []
    test: list[ECGHeaderRecord] = []
    for target in (0, 1):
        stratum = [record for record in chapman if record.binary_target == target]
        stratum.sort(
            key=lambda record: sha256(
                f"{seed}:{target}:{record.record_id}".encode("utf-8")
            ).digest()
        )
        validation_count = int(round(len(stratum) * validation_fraction))
        test_count = int(round(len(stratum) * test_fraction))
        validation.extend(stratum[:validation_count])
        test.extend(stratum[validation_count : validation_count + test_count])
        train.extend(stratum[validation_count + test_count :])
    split = CSNPatientStratifiedSplit(
        tuple(sorted(train, key=lambda record: record.record_id)),
        tuple(sorted(validation, key=lambda record: record.record_id)),
        tuple(sorted(test, key=lambda record: record.record_id)),
        stress,
    )
    split.assert_disjoint()
    return split


class CSNSingleLeadDataset(Dataset[Mapping[str, object]]):
    """Load one frozen ECG lead and encode it for the optical model."""

    def __init__(
        self,
        records: Sequence[ECGHeaderRecord],
        *,
        lead: str = "II",
        target_sample_rate: int = 250,
        target_samples: int = 2500,
        clip_mv: float = 5.0,
        cache_dir: str | Path | None = None,
    ) -> None:
        if target_sample_rate <= 0 or target_samples <= 0:
            raise ValueError("target sample rate and length must be positive")
        self.records = tuple(records)
        self.lead = str(lead)
        self.target_sample_rate = int(target_sample_rate)
        self.target_samples = int(target_samples)
        self.clip_mv = float(clip_mv)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Mapping[str, object]:
        record = self.records[index]
        signal = self._load_preprocessed(record)
        rails = encode_dual_rail(torch.from_numpy(signal), clip_mv=self.clip_mv)
        return {
            "signal": rails,
            "target": torch.tensor(record.binary_target, dtype=torch.long),
            "record_id": record.record_id,
            "source": record.source,
            "afl_only": torch.tensor(record.is_afl_only, dtype=torch.bool),
        }

    def _cache_path(self, record: ECGHeaderRecord) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / self.lead / f"{record.record_id}_{self.target_sample_rate}hz.npy"

    def _load_preprocessed(self, record: ECGHeaderRecord) -> np.ndarray:
        cache_path = self._cache_path(record)
        if cache_path is not None and cache_path.exists():
            signal = np.load(cache_path, allow_pickle=False)
        else:
            signal = load_single_lead_mv(record, self.lead)
            signal = resample_signal(signal, record.sample_rate, self.target_sample_rate)
            signal = center_and_fix_length(signal, self.target_samples)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, signal.astype(np.float32), allow_pickle=False)
        if signal.shape != (self.target_samples,):
            raise ValueError(f"cached ECG has shape {signal.shape}, expected {(self.target_samples,)}")
        return signal.astype(np.float32, copy=False)


class CSNCachedLeadDataset(Dataset[Mapping[str, object]]):
    """Memory-mapped preprocessed lead cache used by fast GPU iterations."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        lead: str,
        record_ids: Sequence[str] | None = None,
        clip_mv: float = 5.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        metadata_path = self.cache_dir / "metadata.json"
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("format") != "csn_single_lead_cache_v1":
            raise ValueError("unsupported CSN ECG cache")
        if lead not in self.metadata["leads"]:
            raise KeyError(f"lead {lead!r} is not cached")
        all_ids = tuple(self.metadata["record_ids"])
        id_to_index = {record_id: index for index, record_id in enumerate(all_ids)}
        if record_ids is None:
            self.indices = tuple(range(len(all_ids)))
        else:
            missing = [record_id for record_id in record_ids if record_id not in id_to_index]
            if missing:
                raise KeyError(f"{len(missing)} requested records are absent from cache")
            self.indices = tuple(id_to_index[record_id] for record_id in record_ids)
        self.lead = lead
        self.clip_mv = float(clip_mv)
        self.signals = np.load(self.cache_dir / self.metadata["files"][lead], mmap_mode="r")
        expected_shape = (len(all_ids), int(self.metadata["target_samples"]))
        if self.signals.shape != expected_shape:
            raise ValueError(f"cache shape {self.signals.shape} != metadata {expected_shape}")
        self.record_ids = all_ids
        self.targets = tuple(int(value) for value in self.metadata["targets"])
        self.sources = tuple(self.metadata["sources"])
        self.afl_only = tuple(bool(value) for value in self.metadata["afl_only"])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Mapping[str, object]:
        index = self.indices[item]
        signal = torch.from_numpy(np.array(self.signals[index], dtype=np.float32, copy=True))
        return {
            "signal": encode_dual_rail(signal, clip_mv=self.clip_mv),
            "target": torch.tensor(self.targets[index], dtype=torch.long),
            "record_id": self.record_ids[index],
            "source": self.sources[index],
            "afl_only": torch.tensor(self.afl_only[index], dtype=torch.bool),
        }


def load_single_lead_mv(record: ECGHeaderRecord, lead: str) -> np.ndarray:
    try:
        lead_index = record.leads.index(lead)
    except ValueError as error:
        raise KeyError(f"lead {lead!r} not present in {record.record_id}: {record.leads}") from error
    try:
        from scipy.io import loadmat
    except ImportError as error:  # pragma: no cover - environment contract
        raise RuntimeError("scipy is required to read PhysioNet MAT waveforms") from error
    payload = loadmat(record.waveform_path)
    if "val" not in payload:
        raise KeyError(f"MAT waveform lacks 'val': {record.waveform_path}")
    digital = np.asarray(payload["val"])
    if digital.ndim != 2:
        raise ValueError(f"unexpected waveform shape {digital.shape}: {record.waveform_path}")
    if digital.shape[0] != len(record.signals) and digital.shape[1] == len(record.signals):
        digital = digital.T
    if digital.shape[0] != len(record.signals):
        raise ValueError(f"waveform lead count {digital.shape[0]} != header {len(record.signals)}")
    spec = record.signals[lead_index]
    physical = (digital[lead_index].astype(np.float32) - float(spec.baseline)) / float(spec.gain)
    units = spec.units.lower()
    if units in {"uv", "µv", "μv"}:
        physical = physical / 1000.0
    elif units != "mv":
        raise ValueError(f"unsupported ECG units {spec.units!r} in {record.record_id}")
    return physical.astype(np.float32, copy=False)


def resample_signal(signal: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return signal.astype(np.float32, copy=False)
    from math import gcd
    from scipy.signal import resample_poly

    divisor = gcd(int(source_rate), int(target_rate))
    result = resample_poly(
        signal.astype(np.float32, copy=False),
        up=target_rate // divisor,
        down=source_rate // divisor,
    )
    return np.asarray(result, dtype=np.float32)


def center_and_fix_length(signal: np.ndarray, target_samples: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    signal = signal - np.median(signal)
    if signal.size > target_samples:
        start = (signal.size - target_samples) // 2
        signal = signal[start : start + target_samples]
    elif signal.size < target_samples:
        left = (target_samples - signal.size) // 2
        right = target_samples - signal.size - left
        signal = np.pad(signal, (left, right), mode="constant")
    return signal.astype(np.float32, copy=False)


def summarize_records(records: Sequence[ECGHeaderRecord]) -> dict[str, object]:
    diagnosis_counts: dict[str, int] = {}
    for record in records:
        for diagnosis in record.diagnoses:
            diagnosis_counts[diagnosis] = diagnosis_counts.get(diagnosis, 0) + 1
    return {
        "records": len(records),
        "sources": {
            source: sum(record.source == source for record in records)
            for source in ("chapman_shaoxing", "ningbo")
        },
        "afib_positive": sum(record.is_afib for record in records),
        "afl_any": sum(record.is_afl for record in records),
        "afl_only": sum(record.is_afl_only for record in records),
        "afib_and_afl": sum(record.is_afib and record.is_afl for record in records),
        "non_afib": sum(not record.is_afib for record in records),
        "multi_label": sum(len(record.diagnoses) > 1 for record in records),
        "missing_diagnosis": sum(not record.diagnoses for record in records),
        "sample_rates": sorted({record.sample_rate for record in records}),
        "sample_counts": sorted({record.sample_count for record in records}),
        "lead_orders": sorted({record.leads for record in records}),
        "diagnosis_counts": dict(sorted(diagnosis_counts.items(), key=lambda item: (-item[1], item[0]))),
    }


def iter_manifest_paths(
    sha256_manifest: str | Path,
    *,
    suffix: str,
) -> Iterator[str]:
    for line in Path(sha256_manifest).read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[1].endswith(suffix):
            yield parts[1]


def _parse_signal_line(line: str) -> WFDBSignalSpec:
    tokens = line.split()
    if len(tokens) < 9:
        raise ValueError(f"malformed WFDB signal line: {line!r}")
    gain_token = tokens[2]
    gain_text, _, units = gain_token.partition("/")
    gain_text = gain_text.split("(", 1)[0]
    return WFDBSignalSpec(
        file_name=tokens[0],
        fmt=tokens[1],
        gain=float(gain_text),
        units=units or "mV",
        baseline=float(tokens[4]),
        lead=tokens[-1],
    )


def _parse_optional_age(value: str | None) -> float | None:
    if value is None or value.strip().lower() in {"", "nan", "na", "none"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _record_number(record_id: str) -> int:
    digits = "".join(character for character in record_id if character.isdigit())
    if not digits:
        raise ValueError(f"cannot infer numeric source boundary from record {record_id!r}")
    return int(digits)
