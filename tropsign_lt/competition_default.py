"""Resolve the score front-runner and the maximum-accuracy TT100K fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .accuracy_teacher import sha256_file


DEFAULT_MANIFEST = Path("outputs/tropsign_lt/competition_accuracy_default_20260717.json")
DEFAULT_SCORE_MANIFEST = Path(
    "outputs/tropsign_lt/competition_score_front_runner_20260717.json"
)


@dataclass(frozen=True)
class CompetitionDefault:
    manifest_path: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    validation_accuracy: float
    native_validation_accuracy: float
    trainable_parameters: int
    trainable_optical_macs: int


@dataclass(frozen=True)
class CompetitionScoreFrontRunner:
    manifest_path: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    validation_accuracy: float
    native_validation_accuracy: float
    strict_gazelle_score: float
    native_wall_score_delta: float
    native_gazelle_score_delta: float
    trainable_parameters: int
    trainable_optical_macs: int


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def _repo_path(repo_root: Path, relative: str) -> Path:
    root = repo_root.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"manifest path escapes repository: {relative}")
    return path


def _require_close(left: float, right: float, *, name: str) -> None:
    if abs(float(left) - float(right)) > 1e-12:
        raise ValueError(f"{name} mismatch: {left} != {right}")


def resolve_competition_default(
    repo_root: str | Path,
    manifest: str | Path = DEFAULT_MANIFEST,
) -> CompetitionDefault:
    """Verify hashes/evidence and return the only allowed accuracy default."""

    root = Path(repo_root).resolve()
    manifest_path = Path(manifest)
    if not manifest_path.is_absolute():
        manifest_path = _repo_path(root, str(manifest_path))
    payload = _read_json(manifest_path)
    if payload.get("format") != "tropsign_tt100k_competition_model_manifest_v1":
        raise ValueError("unsupported competition manifest")
    if payload.get("decision") != "KEEP_66K_AS_ACCURACY_DEFAULT":
        raise ValueError("manifest does not select the frozen 66k accuracy model")
    if payload.get("default_profile") != "accuracy":
        raise ValueError("competition default must be the accuracy profile")
    if payload.get("official_test_access_for_this_decision") is not False:
        raise ValueError("accuracy-default decision must remain validation-only")

    model = payload["model"]
    checkpoint_path = _repo_path(root, str(model["checkpoint"]))
    checkpoint_sha = str(model["checkpoint_sha256"])
    if sha256_file(checkpoint_path) != checkpoint_sha:
        raise ValueError("competition checkpoint hash mismatch")

    selection_path = _repo_path(root, str(model["selection"]))
    if sha256_file(selection_path) != str(model["selection_sha256"]):
        raise ValueError("competition selection hash mismatch")
    selection = _read_json(selection_path)
    representative = selection["representative"]
    if str(representative["checkpoint_sha256"]) != checkpoint_sha:
        raise ValueError("selection points to a different checkpoint")
    validation = payload["validation_evidence"]
    _require_close(
        representative["accuracy"], validation["top1_accuracy"], name="validation accuracy"
    )
    _require_close(representative["macro_f1"], validation["macro_f1"], name="validation F1")
    if int(representative["correct"]) != int(validation["correct"]):
        raise ValueError("validation correct-count mismatch")
    if int(representative["samples"]) != int(validation["samples"]):
        raise ValueError("validation sample-count mismatch")
    for key in (
        "trainable_parameters",
        "trainable_optical_macs",
        "serialized_weights_bytes",
        "optical_linear_ratio",
    ):
        if model[key] != selection["resources"][key]:
            raise ValueError(f"resource mismatch: {key}")

    native = payload["native_confirmation"]
    native_path = _repo_path(root, str(native["result"]))
    if sha256_file(native_path) != str(native["result_sha256"]):
        raise ValueError("native confirmation hash mismatch")
    native_result = _read_json(native_path)
    if str(native_result["checkpoint_sha256"]) != checkpoint_sha:
        raise ValueError("native result used a different checkpoint")
    if native_result.get("decision") != "KEEP":
        raise ValueError("native confirmation did not pass its frozen gates")
    _require_close(
        native_result["compiled"]["accuracy"],
        native["native_accuracy"],
        name="native validation accuracy",
    )
    _require_close(
        native_result["reference_strict_fake"]["accuracy"],
        native["strict_fake_accuracy"],
        name="strict-fake validation accuracy",
    )

    return CompetitionDefault(
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha,
        validation_accuracy=float(validation["top1_accuracy"]),
        native_validation_accuracy=float(native["native_accuracy"]),
        trainable_parameters=int(model["trainable_parameters"]),
        trainable_optical_macs=int(model["trainable_optical_macs"]),
    )


def resolve_score_front_runner(
    repo_root: str | Path,
    manifest: str | Path = DEFAULT_SCORE_MANIFEST,
) -> CompetitionScoreFrontRunner:
    """Verify and return the profile selected by the reference total score."""

    root = Path(repo_root).resolve()
    manifest_path = Path(manifest)
    if not manifest_path.is_absolute():
        manifest_path = _repo_path(root, str(manifest_path))
    payload = _read_json(manifest_path)
    if payload.get("format") != "tropsign_tt100k_competition_score_front_runner_manifest_v1":
        raise ValueError("unsupported score-front-runner manifest")
    if payload.get("decision") != "KEEP_EARLY_STRIDE_AS_SCORE_FRONT_RUNNER":
        raise ValueError("manifest does not select the frozen score front-runner")
    if payload.get("default_profile") != "score":
        raise ValueError("competition front-runner must use the score profile")
    if payload.get("official_test_access_for_this_decision") is not False:
        raise ValueError("score decision must remain validation-only")

    scoring = payload["scoring_contract"]
    source_path = _repo_path(root, str(scoring["source"]))
    if sha256_file(source_path) != str(scoring["source_sha256"]):
        raise ValueError("scoring-rule source hash mismatch")
    audit_path = _repo_path(root, str(scoring["score_audit"]))
    if sha256_file(audit_path) != str(scoring["score_audit_sha256"]):
        raise ValueError("score audit hash mismatch")
    audit = _read_json(audit_path)
    if audit.get("decision") != "KEEP_EARLY_STRIDE_AS_SCORE_FRONT_RUNNER":
        raise ValueError("score audit does not keep early-stride")
    if audit.get("score_front_runner") != "early66":
        raise ValueError("score audit front-runner changed")

    model = payload["model"]
    checkpoint_path = _repo_path(root, str(model["checkpoint"]))
    checkpoint_sha = str(model["checkpoint_sha256"])
    if sha256_file(checkpoint_path) != checkpoint_sha:
        raise ValueError("score-front-runner checkpoint hash mismatch")
    selection_path = _repo_path(root, str(model["selection"]))
    if sha256_file(selection_path) != str(model["selection_sha256"]):
        raise ValueError("score-front-runner selection hash mismatch")
    selection = _read_json(selection_path)
    if str(selection["selected_checkpoint_sha256"]) != checkpoint_sha:
        raise ValueError("score-front-runner selection points to another checkpoint")
    for key in (
        "trainable_parameters",
        "trainable_optical_macs",
        "serialized_weights_bytes",
        "optical_linear_ratio",
    ):
        if model[key] != selection["resources"][key]:
            raise ValueError(f"score-front-runner resource mismatch: {key}")

    evidence = payload["evidence"]
    _require_close(
        selection["selected_validation"]["accuracy"],
        evidence["strict_full_validation_accuracy"],
        name="score-profile validation accuracy",
    )
    early_audit = audit["profiles"]["early66"]
    if str(early_audit["selection_sha256"]) != str(model["selection_sha256"]):
        raise ValueError("score audit used another early-stride selection")
    _require_close(
        early_audit["strict_accuracy_gazelle_score"]["total"],
        evidence["strict_gazelle_score"],
        name="strict Gazelle score",
    )
    comparisons = audit["comparisons"]
    early_comparison = comparisons["early_vs_canonical"]
    for key in (
        "strict_gazelle_total_delta",
        "matched_native_wall_total_delta",
        "matched_native_gazelle_total_delta",
    ):
        if float(early_comparison[key]) <= 0.0:
            raise ValueError(f"early-stride no longer wins: {key}")
    if max(float(value) for value in comparisons["double_vs_canonical"].values()) >= 0.0:
        raise ValueError("double-early is no longer dominated by native score")

    native = evidence["matched_native_validation"]
    native_source = _repo_path(root, str(native["source"]))
    if sha256_file(native_source) != str(native["source_sha256"]):
        raise ValueError("matched-native score source hash mismatch")
    fallback = payload["accuracy_fallback"]
    fallback_path = _repo_path(root, str(fallback["manifest"]))
    if sha256_file(fallback_path) != str(fallback["manifest_sha256"]):
        raise ValueError("accuracy fallback manifest hash mismatch")
    resolve_competition_default(root, fallback_path)

    return CompetitionScoreFrontRunner(
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha,
        validation_accuracy=float(evidence["strict_full_validation_accuracy"]),
        native_validation_accuracy=float(native["early_stride_accuracy"]),
        strict_gazelle_score=float(evidence["strict_gazelle_score"]),
        native_wall_score_delta=float(native["wall_score_delta"]),
        native_gazelle_score_delta=float(native["gazelle_score_delta"]),
        trainable_parameters=int(model["trainable_parameters"]),
        trainable_optical_macs=int(model["trainable_optical_macs"]),
    )
