from __future__ import annotations

import json
import os
import shutil
import stat
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import loraforge.selection as selection_module
from loraforge.config import DataConfig, default_config
from loraforge.data import DatasetBundle, Example, Split
from loraforge.final_test import (
    COMPLETED_ATTEMPT_FIELDS,
    CONFIRMATION,
    DECODING_NOTE,
    DELTA_NOTE,
    FINAL_ATTEMPT,
    FINAL_ATTEMPT_NOTE,
    FINAL_ATTEMPT_SCHEMA_VERSION,
    FINAL_ATTEMPT_STAGE,
    _claim_final_test_attempt,
    _replace_final_test_attempt,
    _system_block,
    run_final_test,
    verify_final_report,
)
from loraforge.metrics import evaluation_block, fit_temperature
from loraforge.provenance import (
    AUDITED_PACKAGES,
    EvidenceError,
    load_logits,
    read_json,
    save_logits,
    sha256_array,
    sha256_directory,
    sha256_file,
    sha256_labels,
    verify_directory_snapshot,
    write_json,
)
from loraforge.selection import (
    FROZEN_SELECTION,
    build_frozen_selection,
    require_frozen_selection,
    verify_frozen_selection,
    verify_training_report,
)
from loraforge.training import optimizer_step_count, training_argument_kwargs


LABELS = [index % 4 for index in range(40)]


def synthetic_config():
    return replace(
        default_config(),
        data=DataConfig(
            train_per_class=10,
            validation_per_class=10,
            publisher_test_rows=len(LABELS),
        ),
    )


def logits_for(labels, margin: float, seed: int) -> np.ndarray:
    """Noisy logits nudged toward the truth; a larger margin means a better system."""
    rng = np.random.default_rng(seed)
    values = rng.normal(scale=1.5, size=(len(labels), 4))
    values[np.arange(len(labels)), np.asarray(labels)] += margin
    return values.astype(np.float32)


def write_adapter(
    root: Path, relative: str, payload: str, *, config=None
) -> str:
    directory = root / relative
    directory.mkdir(parents=True, exist_ok=True)
    config = config or synthetic_config()
    write_json(
        {
            "base_model_name_or_path": config.model_name,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": config.lora.rank,
            "lora_alpha": config.lora.alpha,
            "lora_dropout": config.lora.dropout,
            "bias": config.lora.bias,
            "target_modules": list(reversed(config.lora.target_modules)),
            "rank_pattern": {},
            "alpha_pattern": {},
            "revision": None,
        },
        directory / "adapter_config.json",
    )
    (directory / "adapter_model.safetensors").write_text(payload, encoding="utf-8")
    return relative


def make_training_run(
    root: Path,
    *,
    config=None,
    epoch_margins=(1.5, 2.5),
    epoch_seeds=(11, 12),
    base_margin: float = 0.4,
) -> dict:
    """Write a complete synthetic training run whose numbers match its own logits."""
    config = config or synthetic_config()
    base_logits = logits_for(LABELS, base_margin, seed=1)
    epochs = []
    for index, (margin, seed) in enumerate(zip(epoch_margins, epoch_seeds), start=1):
        logits = logits_for(LABELS, margin, seed=seed)
        relative = write_adapter(
            root,
            f"adapters/epoch-{index}",
            f"weights-{index}",
            config=config,
        )
        epochs.append(
            {
                "epoch": index,
                "adapter_dir": relative,
                "adapter_hashes": sha256_directory(root / relative),
                "validation": evaluation_block(logits, LABELS),
                "validation_logits": save_logits(
                    logits, root, f"outputs/logits/tuned-validation-epoch-{index}.npy"
                ),
            }
        )
    best = max(epochs, key=lambda entry: entry["validation"]["macro_f1"])
    selected = write_adapter(
        root,
        "adapters/selected",
        f"weights-{best['epoch']}",
        config=config,
    )
    base_metrics = evaluation_block(base_logits, LABELS)
    write_json(
        {
            "schema_version": 1,
            "model": config.model_name,
            "model_revision": config.model_revision,
            "split": "validation",
            "test_evaluated": False,
            "metrics_before_temperature": base_metrics,
        },
        root / "outputs" / "base-validation.json",
    )
    report = {
        "schema_version": 1,
        "model": config.model_name,
        "model_revision": config.model_revision,
        "config": json.loads(json.dumps(config.to_dict())),
        "test_evaluated": False,
        "train_rows": 4 * config.data.train_per_class,
        "validation_rows": len(LABELS),
        "validation_label_sha256": sha256_labels(LABELS),
        "baseline_agreement": {
            "phase_one_macro_f1": base_metrics["macro_f1"],
            "rescored_macro_f1": base_metrics["macro_f1"],
            "absolute_difference": 0.0,
            "tolerance": 0.005,
            "agrees": True,
        },
        "base_validation_metrics": base_metrics,
        "base_validation_logits": save_logits(
            base_logits, root, "outputs/logits/base-validation.npy"
        ),
        "epochs": epochs,
        "selection": {
            "rule": "max validation macro_f1; exact tie resolved to the earlier epoch",
            "selected_epoch": best["epoch"],
            "selected_adapter_dir": selected,
            "selected_adapter_hashes": sha256_directory(root / selected),
        },
    }
    write_json(report, root / "outputs" / "training-report.json")
    return report


def upgrade_to_manifest_bound_report(
    root: Path, report: dict, *, config=None
) -> dict:
    config = config or synthetic_config()
    total_parameters = 7_250_000_000
    trainable_parameters = config.lora.rank * 2_621_440
    report["schema_version"] = 2
    report["environment"] = {
        "python": "3.12.0",
        "platform": "test-host",
        "packages": {name: "test-version" for name in AUDITED_PACKAGES},
        "gpu_name": "Tesla T4",
        "cuda_available": True,
        "cuda_version": "12.8",
    }
    report["training_arguments"] = {
        "output_dir": str(root / "outputs" / "trainer"),
        "num_train_epochs": config.training.epochs,
        "learning_rate": config.training.learning_rate,
        "per_device_train_batch_size": config.training.per_device_train_batch_size,
        "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
        "gradient_checkpointing": config.training.gradient_checkpointing,
        "optim": config.training.optimizer,
        "fp16": True,
        "seed": config.data.seed,
        "warmup_ratio": config.training.warmup_ratio,
    }
    report["parameters"] = {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "trainable_percent": 100 * trainable_parameters / total_parameters,
        "stored_tensor_elements": 3_625_000_000,
        "counting_note": "synthetic parameter audit",
        "only_lora_parameters_trainable": True,
    }
    manifest_path = root / "outputs" / "pretraining-manifest.json"
    write_json(
        {
            "schema_version": 1,
            "created_at_utc": "2026-09-25T16:00:00Z",
            "stage": "before_optimizer_training",
            "test_loaded": False,
            "config": report["config"],
            "environment": report["environment"],
            "training_arguments": report["training_arguments"],
            "parameters": report["parameters"],
        },
        manifest_path,
    )
    report["pretraining_manifest"] = {
        "path": "outputs/pretraining-manifest.json",
        "sha256": sha256_file(manifest_path),
    }
    return report


def make_final_report(root: Path, *, tuned_margin: float = 2.5) -> dict:
    frozen = read_json(root / "outputs" / "frozen-selection.json")
    training = read_json(root / "outputs" / "training-report.json")
    base_logits = logits_for(LABELS, 0.4, seed=21)
    tuned_logits = logits_for(LABELS, tuned_margin, seed=22)
    base = _system_block(base_logits, LABELS, frozen["validation"]["base"]["temperature"], 3.0)
    tuned = _system_block(tuned_logits, LABELS, frozen["validation"]["tuned"]["temperature"], 3.2)
    report = {
        "schema_version": 1,
        "created_at_utc": frozen["created_at_utc"],
        "test_evaluated": True,
        "test_evaluations_run": 1,
        "split": "publisher test",
        "rows": len(LABELS),
        "test_label_sha256": sha256_labels(LABELS),
        "test_row_ids_sha256": "synthetic-test-row-ids",
        "model": frozen["model"],
        "model_revision": frozen["model_revision"],
        "selected_epoch": frozen["selected_epoch"],
        "config": training["config"],
        "selected_adapter_hashes": frozen["selected_adapter_hashes"],
        "environment": {
            "python": "3.12.0",
            "platform": "test-host",
            "packages": {name: "test-version" for name in AUDITED_PACKAGES},
            "gpu_name": "Tesla T4",
            "cuda_available": True,
            "cuda_version": "12.8",
        },
        "decoding": DECODING_NOTE,
        "systems": {
            "base": {**base, "logits": save_logits(base_logits, root, "outputs/logits/base-test.npy")},
            "tuned": {
                **tuned,
                "logits": save_logits(tuned_logits, root, "outputs/logits/tuned-test.npy"),
            },
        },
        "delta": {
            "macro_f1": tuned["metrics_before_temperature"]["macro_f1"]
            - base["metrics_before_temperature"]["macro_f1"],
            "accuracy": tuned["metrics_before_temperature"]["accuracy"]
            - base["metrics_before_temperature"]["accuracy"],
            "ece_after_temperature": tuned["metrics_after_temperature"]["calibration"]["ece"]
            - base["metrics_after_temperature"]["calibration"]["ece"],
            "note": DELTA_NOTE,
        },
    }
    write_json(report, root / "outputs" / "final-test-report.json")
    frozen["test_evaluated"] = True
    frozen["test_evaluated_at_utc"] = report["created_at_utc"]
    write_json(frozen, root / "outputs" / "frozen-selection.json")
    return report


def write_completed_final_attempt(root: Path, report: dict) -> dict:
    attempt = {
        "schema_version": FINAL_ATTEMPT_SCHEMA_VERSION,
        "created_at_utc": report["created_at_utc"],
        "status": "completed",
        "stage": FINAL_ATTEMPT_STAGE,
        "selected_epoch": report["selected_epoch"],
        "note": FINAL_ATTEMPT_NOTE,
        "completed_at_utc": report["created_at_utc"],
        "final_report": "outputs/final-test-report.json",
        "final_report_sha256": sha256_file(root / "outputs" / "final-test-report.json"),
        "frozen_selection": str(FROZEN_SELECTION),
        "frozen_selection_sha256": sha256_file(root / FROZEN_SELECTION),
    }
    assert set(attempt) == set(COMPLETED_ATTEMPT_FIELDS)
    write_json(attempt, root / FINAL_ATTEMPT)
    return attempt


def test_frozen_selection_records_two_separate_validation_temperatures(tmp_path) -> None:
    make_training_run(tmp_path)
    frozen = build_frozen_selection(root=tmp_path, labels=LABELS)
    assert frozen["selected_epoch"] == 2
    assert frozen["test_evaluated"] is False
    base_temperature = frozen["validation"]["base"]["temperature"]
    tuned_temperature = frozen["validation"]["tuned"]["temperature"]
    assert base_temperature != tuned_temperature
    assert base_temperature == pytest.approx(
        fit_temperature(logits_for(LABELS, 0.4, seed=1), LABELS)
    )
    # calibration may not move the decision, only the confidence
    assert (
        frozen["validation"]["tuned"]["metrics_after_temperature"]["macro_f1"]
        == frozen["validation"]["tuned"]["metrics"]["macro_f1"]
    )


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("schema_version", True, "schema_version"),
        ("created_at_utc", "not-a-timestamp", "created_at_utc"),
        ("test_evaluated", 0, "test_evaluated"),
    ],
)
def test_frozen_selection_envelope_is_strictly_typed(
    tmp_path, field, replacement, message
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen[field] = replacement
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match=message):
        verify_frozen_selection(root=tmp_path, labels=LABELS)


def test_frozen_selection_rejects_unsupported_top_level_claims(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["unsupported_claim"] = "unverified"
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match="unexpected=.*unsupported_claim"):
        verify_frozen_selection(root=tmp_path, labels=LABELS)


def test_frozen_temperature_must_be_a_json_number(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["validation"]["base"]["temperature"] = str(
        frozen["validation"]["base"]["temperature"]
    )
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match="finite JSON number"):
        verify_frozen_selection(root=tmp_path, labels=LABELS)


def test_selection_tie_break_is_honoured_end_to_end(tmp_path) -> None:
    make_training_run(tmp_path, epoch_margins=(2.5, 2.5), epoch_seeds=(12, 12))
    report = read_json(tmp_path / "outputs" / "training-report.json")
    assert (
        report["epochs"][0]["validation"]["macro_f1"]
        == report["epochs"][1]["validation"]["macro_f1"]
    )
    assert verify_training_report(report, root=tmp_path, labels=LABELS)["epoch"] == 1


def test_freezing_twice_is_refused(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    with pytest.raises(EvidenceError, match="already frozen"):
        build_frozen_selection(root=tmp_path, labels=LABELS)


def test_delayed_freeze_preserves_the_competing_consumed_gate(tmp_path, monkeypatch) -> None:
    make_training_run(tmp_path)
    target = tmp_path / FROZEN_SELECTION
    original_verify = selection_module.verify_training_report

    def verify_after_competing_freeze(*args, **kwargs):
        with monkeypatch.context() as inner:
            inner.setattr(selection_module, "verify_training_report", original_verify)
            build_frozen_selection(root=tmp_path, labels=LABELS)
        report = make_final_report(tmp_path)
        write_completed_final_attempt(tmp_path, report)
        return original_verify(*args, **kwargs)

    monkeypatch.setattr(
        selection_module, "verify_training_report", verify_after_competing_freeze
    )
    with pytest.raises(EvidenceError, match="already frozen"):
        build_frozen_selection(root=tmp_path, labels=LABELS)

    attempt = read_json(tmp_path / FINAL_ATTEMPT)
    assert sha256_file(target) == attempt["frozen_selection_sha256"]
    assert read_json(target)["test_evaluated"] is True


def test_freezing_refuses_a_dangling_gate_symlink(tmp_path) -> None:
    make_training_run(tmp_path)
    target = tmp_path / FROZEN_SELECTION
    missing = tmp_path / "missing.json"
    target.symlink_to(missing)

    with pytest.raises(EvidenceError, match="already frozen"):
        build_frozen_selection(root=tmp_path, labels=LABELS)

    assert target.is_symlink()
    assert not missing.exists()


def test_interrupted_freeze_write_leaves_no_gate_and_can_retry(tmp_path, monkeypatch) -> None:
    make_training_run(tmp_path)
    target = tmp_path / FROZEN_SELECTION
    original_outputs = set(target.parent.iterdir())

    def interrupt_write(payload, path):
        path.write_text("{", encoding="utf-8")
        raise OSError("simulated interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(selection_module, "write_json", interrupt_write)
        with pytest.raises(OSError, match="simulated interrupted write"):
            build_frozen_selection(root=tmp_path, labels=LABELS)

    assert set(target.parent.iterdir()) == original_outputs
    frozen = build_frozen_selection(root=tmp_path, labels=LABELS)
    assert read_json(target) == frozen


def test_hand_edited_macro_f1_in_the_training_report_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    path = tmp_path / "outputs" / "training-report.json"
    report = read_json(path)
    report["epochs"][1]["validation"]["macro_f1"] = 0.99
    write_json(report, path)
    with pytest.raises(EvidenceError, match="recompute"):
        verify_training_report(read_json(path), root=tmp_path, labels=LABELS)


def test_hand_edited_per_class_metric_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    path = tmp_path / "outputs" / "training-report.json"
    report = read_json(path)
    report["epochs"][1]["validation"]["per_class"]["World"]["recall"] = 0.99

    with pytest.raises(EvidenceError, match=r"epoch-2\.per_class\.World\.recall"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("confusion_matrix", 0, 2), False),
        (("confusion_matrix", 1, 0), True),
        (("invalid_prediction_rate",), False),
    ],
)
def test_boolean_metric_scalars_cannot_alias_numeric_evidence(
    tmp_path, path, replacement
) -> None:
    report = make_training_run(tmp_path)
    metric = report["base_validation_metrics"]
    target = metric
    for key in path[:-1]:
        target = target[key]
    assert target[path[-1]] == replacement
    target[path[-1]] = replacement

    with pytest.raises(EvidenceError, match="base_validation"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_baseline_agreement_scalars_must_be_json_numbers(tmp_path) -> None:
    report = make_training_run(tmp_path)
    report["baseline_agreement"]["tolerance"] = str(
        report["baseline_agreement"]["tolerance"]
    )

    with pytest.raises(EvidenceError, match="finite JSON number"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    ("path", "replacement", "message"),
    [
        (("schema_version",), True, "schema_version"),
        (("model",), "unrelated/model", "model"),
        (("model_revision",), "0" * 40, "model_revision"),
        (("test_evaluated",), 0, "test_evaluated"),
        (("train_rows",), True, "train_rows"),
        (("validation_rows",), 39, "validation_rows"),
        (("config", "training", "epochs"), True, "typed experiment schema"),
    ],
)
def test_training_report_provenance_is_bound_to_its_typed_config(
    tmp_path, path, replacement, message
) -> None:
    report = make_training_run(tmp_path)
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement

    with pytest.raises(EvidenceError, match=message):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize("epochs", [[1], [1, 3], [1, True]])
def test_training_report_epoch_sequence_matches_the_config(tmp_path, epochs) -> None:
    report = make_training_run(tmp_path)
    report["epochs"] = [report["epochs"][index - 1] for index in range(len(epochs))]
    for entry, epoch in zip(report["epochs"], epochs):
        entry["epoch"] = epoch

    with pytest.raises(EvidenceError, match="epoch sequence"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_training_report_selection_rule_is_frozen(tmp_path) -> None:
    report = make_training_run(tmp_path)
    report["selection"]["rule"] = "highest score wins"

    with pytest.raises(EvidenceError, match="selection rule"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_manifest_bound_training_report_verifies(tmp_path) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))

    assert verify_training_report(report, root=tmp_path, labels=LABELS)["epoch"] == 2


def test_strict_comparison_verifies_two_real_pretraining_manifests(
    tmp_path, monkeypatch
) -> None:
    from loraforge.compare import compare_report_files

    baseline_config = synthetic_config()
    variant_config = replace(
        baseline_config,
        lora=replace(baseline_config.lora, rank=4, alpha=8),
    )
    report_paths = []
    for name, config in (
        ("baseline", baseline_config),
        ("variant", variant_config),
    ):
        root = tmp_path / name
        report = make_training_run(root, config=config)
        upgrade_to_manifest_bound_report(root, report, config=config)
        report_path = root / "outputs" / "training-report.json"
        write_json(report, report_path)
        report_paths.append(report_path)

    bundle = DatasetBundle(
        train=Split(
            "train",
            tuple(
                Example(
                    row_id=f"train-{index}",
                    text=f"training article {index}",
                    label=index % 4,
                    source_index=index,
                )
                for index in range(40)
            ),
        ),
        validation=Split(
            "validation",
            tuple(
                Example(
                    row_id=f"validation-{index}",
                    text=f"validation article {index}",
                    label=label,
                    source_index=40 + index,
                )
                for index, label in enumerate(LABELS)
            ),
        ),
    )
    load_calls = []

    def load_training_data(*, allow_test, config):
        load_calls.append((allow_test, config))
        assert allow_test is False
        return bundle

    monkeypatch.setattr("loraforge.data.load_dataset", load_training_data)

    comparison = compare_report_files(
        report_paths[0],
        report_paths[1],
        expected_config_changes={"lora.rank", "lora.alpha"},
        verify_evidence=True,
    )

    assert comparison["recorded_controls_match"] is True
    assert comparison["evidence_verified"] is True
    assert comparison["validation_rows_match"] is True
    assert comparison["control_evidence"] == {
        "source": "hash_bound_pretraining_manifests",
        "manifest_bound": True,
        "pretraining_manifests_verified": {
            "baseline": True,
            "variant": True,
        },
        "fields": ["config", "gpu", "packages"],
    }
    assert len(load_calls) == 2


def rewrite_manifest_warmup(
    root: Path, report: dict, warmup_ratio: float, warmup_steps: int
) -> None:
    """Record a run whose TrainingArguments accepted only integer warmup_steps."""
    path = root / "outputs" / "pretraining-manifest.json"
    manifest = read_json(path)
    manifest["config"]["training"]["warmup_ratio"] = warmup_ratio
    del manifest["training_arguments"]["warmup_ratio"]
    manifest["training_arguments"]["warmup_steps"] = warmup_steps
    write_json(manifest, path)
    report["config"] = manifest["config"]
    report["training_arguments"] = manifest["training_arguments"]
    report["pretraining_manifest"]["sha256"] = sha256_file(path)


# The fixture trains for 6 optimizer steps. At ratios 0.0, 0.4 and 0.75,
# ceil(ratio * 6) differs from max(1, round(ratio * 6)); the verifier once used
# the second form while training wrote the first, refusing valid runs.
@pytest.mark.parametrize("warmup_ratio", [0.03, 0.0, 0.4, 0.75])
def test_manifest_accepts_the_warmup_steps_training_writes(tmp_path, warmup_ratio) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    base = synthetic_config()
    config = replace(base, training=replace(base.training, warmup_ratio=warmup_ratio))
    supported = (set(report["training_arguments"]) - {"warmup_ratio"}) | {"warmup_steps"}
    written = training_argument_kwargs(
        config,
        supported,
        output_dir=report["training_arguments"]["output_dir"],
        total_optimizer_steps=optimizer_step_count(config, report["train_rows"]),
    )["warmup_steps"]
    rewrite_manifest_warmup(tmp_path, report, warmup_ratio, written)

    assert verify_training_report(report, root=tmp_path, labels=LABELS)["epoch"] == 2


def test_manifest_rejects_warmup_steps_training_would_not_write(tmp_path) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    # 0.4 of 6 optimizer steps: training writes ceil(2.4) = 3, never 2.
    rewrite_manifest_warmup(tmp_path, report, 0.4, 2)

    with pytest.raises(EvidenceError, match="warmup_steps does not match config"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    "value", ["not-a-dateZ", "2026-13-01T00:00:00Z", "2026-09-25T16:00:00", 20260925]
)
def test_pretraining_manifest_timestamp_must_be_a_real_utc_time(tmp_path, value) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    path = tmp_path / "outputs" / "pretraining-manifest.json"
    manifest = read_json(path)
    manifest["created_at_utc"] = value
    write_json(manifest, path)
    report["pretraining_manifest"]["sha256"] = sha256_file(path)

    with pytest.raises(EvidenceError, match="pre-training manifest created_at_utc must be"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    ("relative_path", "label"),
    [("adapters/epoch-1", "epoch-1"), ("adapters/selected", "selected")],
)
def test_a_missing_adapter_directory_is_reported_as_missing(
    tmp_path, relative_path, label
) -> None:
    report = make_training_run(tmp_path)
    shutil.rmtree(tmp_path / relative_path)

    with pytest.raises(EvidenceError, match=rf"^{label} adapter directory .* is missing"):
        verify_training_report(report, root=tmp_path, labels=LABELS)
    # Reports-only verification never needed the files.
    assert verify_training_report(
        report, root=tmp_path, labels=LABELS, verify_adapters=False
    )["epoch"] == 2


def test_schema_v2_training_report_requires_the_pretraining_manifest(tmp_path) -> None:
    report = make_training_run(tmp_path)
    report["schema_version"] = 2

    with pytest.raises(EvidenceError, match="pretraining_manifest reference"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_schema_v2_training_report_rejects_non_standard_json_numbers(tmp_path) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    report["loss_curve"] = [{"loss": 0.5, "grad_norm": float("nan")}]

    with pytest.raises(EvidenceError, match="non-finite JSON number"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_edited_pretraining_manifest_is_rejected_by_its_retained_hash(tmp_path) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    path = tmp_path / "outputs" / "pretraining-manifest.json"
    manifest = read_json(path)
    manifest["environment"]["gpu_name"] = "Imaginary H100"
    write_json(manifest, path)

    with pytest.raises(EvidenceError, match="manifest hash"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_rehashed_manifest_must_still_match_the_training_report(tmp_path) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    path = tmp_path / "outputs" / "pretraining-manifest.json"
    manifest = read_json(path)
    manifest["environment"]["gpu_name"] = "Imaginary H100"
    write_json(manifest, path)
    report["pretraining_manifest"]["sha256"] = sha256_file(path)

    with pytest.raises(EvidenceError, match="environment does not match"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize("field", ["environment", "training_arguments", "parameters"])
def test_manifest_control_blocks_keep_their_declared_object_types(
    tmp_path, field
) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    path = tmp_path / "outputs" / "pretraining-manifest.json"
    manifest = read_json(path)
    manifest[field] = []
    report[field] = []
    write_json(manifest, path)
    report["pretraining_manifest"]["sha256"] = sha256_file(path)

    with pytest.raises(EvidenceError, match=rf"pre-training manifest {field}"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    ("path", "replacement", "message"),
    [
        (("environment", "packages"), {}, "audited package versions"),
        (("environment", "cuda_available"), 1, "JSON boolean"),
        (("training_arguments", "num_train_epochs"), True, "does not match config"),
        (("training_arguments", "warmup_ratio"), True, "does not match config"),
        (("parameters", "total_parameters"), True, "positive integer"),
        (("parameters", "trainable_percent"), 0.0, "does not match its counts"),
        (
            ("parameters", "only_lora_parameters_trainable"),
            False,
            "only LoRA parameters",
        ),
    ],
)
def test_manifest_control_values_keep_their_declared_schema(
    tmp_path, path, replacement, message
) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    manifest_path = tmp_path / "outputs" / "pretraining-manifest.json"
    manifest = read_json(manifest_path)
    manifest[path[0]][path[1]] = replacement
    report[path[0]][path[1]] = replacement
    write_json(manifest, manifest_path)
    report["pretraining_manifest"]["sha256"] = sha256_file(manifest_path)

    with pytest.raises(EvidenceError, match=message):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_pretraining_manifest_path_cannot_escape_the_evidence_root(tmp_path) -> None:
    report = upgrade_to_manifest_bound_report(tmp_path, make_training_run(tmp_path))
    report["pretraining_manifest"]["path"] = "../pretraining-manifest.json"

    with pytest.raises(EvidenceError, match="canonical outputs path"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_training_report_requires_the_phase_one_baseline_agreement(tmp_path) -> None:
    report = make_training_run(tmp_path)
    del report["baseline_agreement"]

    with pytest.raises(EvidenceError, match="baseline_agreement must be an object"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("phase_one_macro_f1", 0.5),
        ("rescored_macro_f1", 0.5),
        ("absolute_difference", 0.5),
        ("tolerance", 0.5),
        ("agrees", 1),
    ],
)
def test_training_report_baseline_agreement_is_recomputed(
    tmp_path, field, replacement
) -> None:
    report = make_training_run(tmp_path)
    report["baseline_agreement"][field] = replacement

    with pytest.raises(EvidenceError, match=rf"baseline_agreement\.{field}"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("schema_version", True),
        ("model", "unrelated/model"),
        ("model_revision", "0" * 40),
        ("split", "test"),
        ("test_evaluated", 0),
    ],
)
def test_phase_one_baseline_provenance_matches_the_training_protocol(
    tmp_path, field, replacement
) -> None:
    report = make_training_run(tmp_path)
    path = tmp_path / "outputs" / "base-validation.json"
    baseline = read_json(path)
    baseline[field] = replacement
    write_json(baseline, path)

    with pytest.raises(EvidenceError, match=rf"phase-one baseline {field}"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_phase_one_baseline_must_be_within_the_frozen_tolerance(tmp_path) -> None:
    report = make_training_run(tmp_path)
    path = tmp_path / "outputs" / "base-validation.json"
    baseline = read_json(path)
    baseline["metrics_before_temperature"]["macro_f1"] = 0.0
    write_json(baseline, path)

    with pytest.raises(EvidenceError, match="disagrees with"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_validation_label_count_is_bound_to_the_config(tmp_path) -> None:
    report = make_training_run(tmp_path)
    report["validation_label_sha256"] = sha256_labels(LABELS[:-4])

    with pytest.raises(EvidenceError, match="validation label count"):
        verify_training_report(report, root=tmp_path, labels=LABELS[:-4])


def test_swapped_logits_file_is_rejected_by_its_hash(tmp_path) -> None:
    make_training_run(tmp_path)
    np.save(
        tmp_path / "outputs" / "logits" / "tuned-validation-epoch-2.npy",
        logits_for(LABELS, 9.0, seed=99),
    )
    with pytest.raises(EvidenceError, match="does not match the recorded"):
        verify_training_report(
            read_json(tmp_path / "outputs" / "training-report.json"), root=tmp_path, labels=LABELS
        )


def test_logit_reference_shape_is_verified(tmp_path) -> None:
    reference = save_logits(
        logits_for(LABELS, 1.0, seed=9),
        tmp_path,
        "outputs/logits/probe.npy",
    )
    reference["shape"] = [1, 4]

    with pytest.raises(EvidenceError, match="shape .* does not match the recorded"):
        load_logits(reference, root=tmp_path)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.zeros((0, 4), dtype=np.float32), r"shape \[rows, 4\]"),
        (np.zeros((3, 1), dtype=np.float32), r"shape \[rows, 4\]"),
        (np.zeros((3, 4), dtype=np.float64), "must use float32"),
        (np.zeros((3, 4), dtype=np.bool_), "must use float32"),
        (np.full((3, 4), np.nan, dtype=np.float32), "only finite"),
    ],
)
def test_saving_logits_rejects_noncanonical_payloads(
    tmp_path, values, message
) -> None:
    with pytest.raises(EvidenceError, match=message):
        save_logits(values, tmp_path, "outputs/logits/probe.npy")


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.zeros((0, 4), dtype=np.float32), r"shape \[rows, 4\]"),
        (np.zeros((3, 1), dtype=np.float32), r"shape \[rows, 4\]"),
        (np.zeros((3, 4), dtype=np.float64), "must use float32"),
        (np.zeros((3, 4), dtype=np.bool_), "must use float32"),
        (np.full((3, 4), np.inf, dtype=np.float32), "only finite"),
    ],
)
def test_loading_logits_rejects_self_consistent_noncanonical_payloads(
    tmp_path, values, message
) -> None:
    path = tmp_path / "outputs" / "logits" / "probe.npy"
    path.parent.mkdir(parents=True)
    np.save(path, values)
    reference = {
        "path": "outputs/logits/probe.npy",
        "shape": list(values.shape),
        "sha256": sha256_array(values),
    }

    with pytest.raises(EvidenceError, match=message):
        load_logits(reference, root=tmp_path)


@pytest.mark.parametrize("recorded_shape", [[True, 4], [3.0, 4], [3, True]])
def test_logit_reference_shape_requires_exact_integer_metadata(
    tmp_path, recorded_shape
) -> None:
    reference = save_logits(
        np.zeros((3, 4), dtype=np.float32),
        tmp_path,
        "outputs/logits/probe.npy",
    )
    reference["shape"] = recorded_shape

    with pytest.raises(EvidenceError, match="positive integer"):
        load_logits(reference, root=tmp_path)


@pytest.mark.parametrize("replacement", ["/tmp/probe.npy", "../probe.npy"])
def test_logit_reference_must_stay_under_its_root(tmp_path, replacement) -> None:
    reference = save_logits(
        logits_for(LABELS, 1.0, seed=10),
        tmp_path,
        "outputs/logits/probe.npy",
    )
    reference["path"] = replacement

    with pytest.raises(EvidenceError, match="repo-relative"):
        load_logits(reference, root=tmp_path)


def test_saving_logits_cannot_escape_the_evidence_root(tmp_path) -> None:
    with pytest.raises(EvidenceError, match="repo-relative"):
        save_logits(logits_for(LABELS, 1.0, seed=11), tmp_path, "../probe.npy")


def test_saved_logit_path_requires_the_npy_suffix(tmp_path) -> None:
    with pytest.raises(EvidenceError, match="must end in .npy"):
        save_logits(logits_for(LABELS, 1.0, seed=12), tmp_path, "outputs/logits/probe")


def test_modified_adapter_file_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    (tmp_path / "adapters" / "epoch-2" / "adapter_model.safetensors").write_text("tampered")
    with pytest.raises(EvidenceError, match="adapter files changed"):
        verify_training_report(
            read_json(tmp_path / "outputs" / "training-report.json"), root=tmp_path, labels=LABELS
        )


def test_self_consistent_adapter_snapshot_must_match_the_reported_protocol(tmp_path) -> None:
    report = make_training_run(tmp_path)
    adapter = tmp_path / "adapters" / "epoch-1"
    path = adapter / "adapter_config.json"
    saved = read_json(path)
    saved["r"] = 4
    write_json(saved, path)
    # Re-hashing makes the snapshot internally consistent; semantic verification
    # must still bind it to the rank-16 experiment config.
    report["epochs"][0]["adapter_hashes"] = sha256_directory(adapter)

    with pytest.raises(EvidenceError, match="saved adapter r=4"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_adapter_snapshot_rejects_payload_symlinks(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    outside = tmp_path / "outside"
    adapter.mkdir()
    outside.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    payload = outside / "adapter_model.safetensors"
    payload.write_text("outside weights", encoding="utf-8")
    (adapter / "adapter_model.safetensors").symlink_to(payload)

    with pytest.raises(EvidenceError, match="must not contain symlinks"):
        sha256_directory(adapter)


def test_adapter_verification_rejects_a_same_content_symlink_swap(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    outside = tmp_path / "outside"
    adapter.mkdir()
    outside.mkdir()
    config = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    config.write_text("{}", encoding="utf-8")
    weights.write_text("recorded weights", encoding="utf-8")
    snapshot = sha256_directory(adapter)

    external_weights = outside / weights.name
    external_weights.write_text("recorded weights", encoding="utf-8")
    weights.unlink()
    weights.symlink_to(external_weights)

    with pytest.raises(EvidenceError, match="must not contain symlinks"):
        verify_directory_snapshot(adapter, snapshot)


@pytest.mark.parametrize("verify_adapters", [False, True])
def test_epoch_adapter_directory_cannot_be_absolute_outside_the_evidence_root(
    tmp_path, verify_adapters
) -> None:
    root = tmp_path / "run"
    report = make_training_run(root)
    outside = write_adapter(tmp_path, "outside-epoch-1", "weights-1")
    report["epochs"][0]["adapter_dir"] = str((tmp_path / outside).resolve())

    with pytest.raises(EvidenceError, match="repo-relative"):
        verify_training_report(
            report,
            root=root,
            labels=LABELS,
            verify_adapters=verify_adapters,
        )


def test_selected_adapter_directory_symlink_cannot_escape_the_evidence_root(tmp_path) -> None:
    root = tmp_path / "run"
    report = make_training_run(root)
    outside = tmp_path / write_adapter(tmp_path, "outside-selected", "weights-2")
    link = root / "adapters" / "linked-selected"
    link.symlink_to(outside, target_is_directory=True)
    report["selection"]["selected_adapter_dir"] = "adapters/linked-selected"

    with pytest.raises(EvidenceError, match="escapes its evidence root"):
        verify_training_report(report, root=root, labels=LABELS)


def test_frozen_adapter_directory_cannot_traverse_outside_the_evidence_root(tmp_path) -> None:
    root = tmp_path / "run"
    make_training_run(root)
    build_frozen_selection(root=root, labels=LABELS)
    write_adapter(tmp_path, "outside-selected", "weights-2")
    path = root / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["selected_adapter_dir"] = "../outside-selected"
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match="repo-relative"):
        require_frozen_selection(root=root)


def test_selected_adapter_model_card_is_mutable_but_payload_is_not(tmp_path) -> None:
    make_training_run(tmp_path)
    report = read_json(tmp_path / "outputs" / "training-report.json")
    selected = tmp_path / "adapters" / "selected"
    (selected / "README.md").write_text("a better model card", encoding="utf-8")

    assert verify_training_report(report, root=tmp_path, labels=LABELS)["epoch"] == 2

    (selected / "unexpected.bin").write_bytes(b"not recorded")
    with pytest.raises(EvidenceError, match="selected epoch checkpoint"):
        verify_training_report(report, root=tmp_path, labels=LABELS)


def test_reports_only_verification_does_not_require_adapter_directories(tmp_path) -> None:
    make_training_run(tmp_path)
    for directory in ("epoch-1", "epoch-2", "selected"):
        for item in (tmp_path / "adapters" / directory).iterdir():
            item.unlink()
        (tmp_path / "adapters" / directory).rmdir()

    selected = verify_training_report(
        read_json(tmp_path / "outputs" / "training-report.json"),
        root=tmp_path,
        labels=LABELS,
        verify_adapters=False,
    )
    assert selected["epoch"] == 2


def test_reports_only_rejects_edited_selected_adapter_hashes(tmp_path) -> None:
    make_training_run(tmp_path)
    path = tmp_path / "outputs" / "training-report.json"
    report = read_json(path)
    report["selection"]["selected_adapter_hashes"]["combined_sha256"] = "0" * 64

    with pytest.raises(EvidenceError, match="selected adapter hashes"):
        verify_training_report(
            report,
            root=tmp_path,
            labels=LABELS,
            verify_adapters=False,
        )


def test_report_claiming_the_wrong_epoch_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    path = tmp_path / "outputs" / "training-report.json"
    report = read_json(path)
    report["selection"]["selected_epoch"] = 1
    write_json(report, path)
    with pytest.raises(EvidenceError, match="the rule"):
        verify_training_report(read_json(path), root=tmp_path, labels=LABELS)


def test_mismatched_validation_labels_are_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    with pytest.raises(EvidenceError, match="labels no longer match"):
        verify_training_report(
            read_json(tmp_path / "outputs" / "training-report.json"),
            root=tmp_path,
            labels=list(reversed(LABELS)),
        )


def test_adapter_changed_after_freezing_blocks_the_test_run(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    (tmp_path / "adapters" / "selected" / "adapter_model.safetensors").write_text("swapped")
    with pytest.raises(EvidenceError, match="changed after selection was frozen"):
        require_frozen_selection(root=tmp_path)


def test_final_test_requires_the_explicit_confirmation(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    with pytest.raises(EvidenceError, match="explicit confirmation"):
        run_final_test(default_config(), confirmation="yes", root=tmp_path)


def test_validation_only_experiment_cannot_access_publisher_test(tmp_path) -> None:
    config = replace(default_config(), test_evaluations_allowed=0)
    config.validate()
    with pytest.raises(EvidenceError, match="validation-only"):
        run_final_test(config, confirmation=CONFIRMATION, root=tmp_path)


def test_boolean_test_budget_cannot_access_publisher_test(tmp_path) -> None:
    config = replace(default_config(), test_evaluations_allowed=True)
    with pytest.raises(ValueError, match="JSON booleans are not a test budget"):
        run_final_test(config, confirmation=CONFIRMATION, root=tmp_path)


def test_final_test_config_must_match_training_before_model_or_test_access(
    tmp_path, monkeypatch
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    config = synthetic_config()
    drifted = replace(
        config,
        training=replace(config.training, per_device_eval_batch_size=1),
    )
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base",
        lambda config: pytest.fail("config drift reached GPU model loading"),
    )
    monkeypatch.setattr(
        "loraforge.data.load_dataset",
        lambda **kwargs: pytest.fail("config drift reached publisher-test loading"),
    )

    with pytest.raises(EvidenceError, match="complete frozen training config"):
        run_final_test(drifted, confirmation=CONFIRMATION, root=tmp_path)


def test_final_test_checks_adapter_protocol_before_loading_the_base_model(
    tmp_path, monkeypatch
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    adapter = tmp_path / "adapters" / "selected"
    config_path = adapter / "adapter_config.json"
    saved = read_json(config_path)
    saved["r"] = 4
    write_json(saved, config_path)
    frozen_path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(frozen_path)
    frozen["selected_adapter_hashes"] = sha256_directory(adapter)
    write_json(frozen, frozen_path)
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base",
        lambda config: pytest.fail("adapter drift reached GPU model loading"),
    )

    with pytest.raises(EvidenceError, match="saved adapter r=4"):
        run_final_test(
            synthetic_config(), confirmation=CONFIRMATION, root=tmp_path
        )


def test_final_test_revalidates_frozen_calibration_before_model_or_test_access(
    tmp_path, monkeypatch
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["validation"]["base"]["temperature"] = 999.0
    write_json(frozen, path)

    validation = Split(
        "validation",
        tuple(
            Example(
                row_id=f"validation-{index}",
                text=f"article {index}",
                label=label,
                source_index=index,
            )
            for index, label in enumerate(LABELS)
        ),
    )

    class TrainOnlyBundle:
        def __init__(self):
            self.validation = validation

    def load_train_only(*, allow_test, config):
        assert allow_test is False
        return TrainOnlyBundle()

    monkeypatch.setattr("loraforge.data.load_dataset", load_train_only)
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base",
        lambda config: pytest.fail("tampered gate reached GPU model loading"),
    )

    with pytest.raises(EvidenceError, match=r"frozen\.base\.temperature"):
        run_final_test(
            synthetic_config(), confirmation=CONFIRMATION, root=tmp_path
        )


def test_second_final_test_run_is_refused(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    with pytest.raises(EvidenceError, match="exactly one test evaluation"):
        run_final_test(default_config(), confirmation=CONFIRMATION, root=tmp_path)


def test_failed_final_test_attempt_blocks_retry_before_model_or_test_access(
    tmp_path, monkeypatch
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    write_json(
        {"schema_version": 1, "status": "failed"},
        tmp_path / FINAL_ATTEMPT,
    )
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base",
        lambda config: pytest.fail("retry reached GPU model loading"),
    )
    monkeypatch.setattr(
        "loraforge.data.load_dataset",
        lambda **kwargs: pytest.fail("retry reached publisher-test loading"),
    )

    with pytest.raises(EvidenceError, match="previous final-test attempt"):
        run_final_test(synthetic_config(), confirmation=CONFIRMATION, root=tmp_path)


def test_final_test_claims_attempt_before_loading_publisher_test(
    tmp_path, monkeypatch
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base", lambda config: (object(), object())
    )
    monkeypatch.setattr(
        "loraforge.modeling.attach_saved_adapter", lambda model, adapter_dir: object()
    )
    monkeypatch.setattr(
        "loraforge.final_test.verify_frozen_selection", lambda **kwargs: {}
    )

    def fail_after_claim(**kwargs):
        attempt = read_json(tmp_path / FINAL_ATTEMPT)
        assert attempt["status"] == "in_progress"
        raise RuntimeError("publisher-test request failed")

    monkeypatch.setattr("loraforge.data.load_dataset", fail_after_claim)

    with pytest.raises(RuntimeError, match="publisher-test request failed"):
        run_final_test(synthetic_config(), confirmation=CONFIRMATION, root=tmp_path)

    failed = read_json(tmp_path / FINAL_ATTEMPT)
    assert failed["status"] == "failed"
    assert failed["error"] == "RuntimeError: publisher-test request failed"


def test_initial_attempt_claim_is_durable_before_publisher_test_access(
    tmp_path, monkeypatch
) -> None:
    synced = []

    def record_fsync(descriptor: int) -> None:
        mode = os.fstat(descriptor).st_mode
        synced.append("directory" if stat.S_ISDIR(mode) else "file")

    monkeypatch.setattr("loraforge.final_test.os.fsync", record_fsync)

    path, attempt = _claim_final_test_attempt(tmp_path, selected_epoch=2)

    assert read_json(path) == attempt
    assert synced == ["file", "directory"]


def test_interrupted_attempt_transition_preserves_the_previous_claim(
    tmp_path, monkeypatch
) -> None:
    attempt_path = tmp_path / FINAL_ATTEMPT
    previous = {
        "schema_version": FINAL_ATTEMPT_SCHEMA_VERSION,
        "status": "in_progress",
    }
    write_json(previous, attempt_path)

    def interrupt_replace(*args) -> None:
        raise OSError("simulated interruption")

    monkeypatch.setattr(
        "loraforge.final_test.os.replace",
        interrupt_replace,
    )

    with pytest.raises(OSError, match="simulated interruption"):
        _replace_final_test_attempt(
            attempt_path,
            {**previous, "status": "failed"},
        )

    assert read_json(attempt_path) == previous
    assert list(attempt_path.parent.glob(f".{attempt_path.name}.*.tmp")) == []


def test_successful_final_test_completes_attempt_claim(tmp_path, monkeypatch) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    test = Split(
        "test",
        tuple(
            Example(
                row_id=f"test-{index}",
                text=f"article {index}",
                label=label,
                source_index=index,
            )
            for index, label in enumerate(LABELS)
        ),
    )

    class FakeModel:
        def disable_adapter(self):
            return nullcontext()

    class FakeBundle:
        def require_test(self):
            return test

    scores = iter(
        [logits_for(LABELS, 0.4, seed=21), logits_for(LABELS, 2.5, seed=22)]
    )
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base", lambda config: (object(), object())
    )
    monkeypatch.setattr(
        "loraforge.modeling.attach_saved_adapter", lambda model, adapter_dir: FakeModel()
    )
    monkeypatch.setattr(
        "loraforge.final_test.verify_frozen_selection", lambda **kwargs: {}
    )
    monkeypatch.setattr("loraforge.data.load_dataset", lambda **kwargs: FakeBundle())
    monkeypatch.setattr(
        "loraforge.modeling.score_class_codes", lambda *args, **kwargs: next(scores)
    )

    report = run_final_test(
        synthetic_config(), confirmation=CONFIRMATION, root=tmp_path
    )

    attempt = read_json(tmp_path / FINAL_ATTEMPT)
    assert attempt["status"] == "completed"
    assert attempt["completed_at_utc"] == report["created_at_utc"]
    assert attempt["final_report"] == "outputs/final-test-report.json"
    assert attempt["final_report_sha256"] == sha256_file(
        tmp_path / "outputs" / "final-test-report.json"
    )
    assert attempt["frozen_selection"] == "outputs/frozen-selection.json"
    assert attempt["frozen_selection_sha256"] == sha256_file(
        tmp_path / "outputs" / "frozen-selection.json"
    )


def test_final_report_verifies_against_its_own_logits(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    verified = verify_final_report(
        root=tmp_path, labels=LABELS, validation_labels=LABELS
    )
    assert verified["verified"] is True
    assert verified["attempt_record_verified"] is False
    assert verified["macro_f1_delta"] > 0


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ((), "final report fields differ"),
        (("environment",), "final report environment fields differ"),
        (("systems", "tuned"), "final report systems.tuned fields differ"),
        (("systems", "tuned", "logits"), "logits reference fields differ"),
    ],
)
def test_final_report_rejects_unsupported_claim_fields(tmp_path, path, message) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    report_path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(report_path)
    target = report
    for key in path:
        target = target[key]
    target["unsupported_claim"] = 999
    write_json(report, report_path)

    with pytest.raises(EvidenceError, match=message):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_completed_final_attempt_is_hash_bound_to_the_report(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    report = make_final_report(tmp_path)
    write_completed_final_attempt(tmp_path, report)

    verified = verify_final_report(
        root=tmp_path, labels=LABELS, validation_labels=LABELS
    )

    assert verified["attempt_record_verified"] is True


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("scoring_seconds", True, "positive finite number"),
        ("scoring_seconds", -1.0, "positive finite number"),
        ("seconds_per_row", 999.0, "does not match scoring_seconds / rows"),
    ],
)
def test_final_report_scoring_times_must_be_typed_and_consistent(
    tmp_path, field, replacement, message
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    report_path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(report_path)
    report["systems"]["tuned"][field] = replacement
    write_json(report, report_path)

    with pytest.raises(EvidenceError, match=message):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("status", "in_progress", "status"),
        ("schema_version", 1, "schema_version"),
        ("selected_epoch", 1, "selected_epoch"),
        ("completed_at_utc", "2026-01-02T00:00:00Z", "completed_at_utc"),
        ("final_report", "outputs/other.json", "final_report"),
        ("final_report_sha256", "0" * 64, "final_report_sha256"),
        ("frozen_selection", "outputs/other.json", "frozen_selection"),
        ("frozen_selection_sha256", "0" * 64, "frozen_selection_sha256"),
        ("created_at_utc", "not-a-timestamp", "created_at_utc"),
        ("created_at_utc", "2099-01-01T00:00:00Z", "predates"),
    ],
)
def test_completed_final_attempt_must_match_the_report(
    tmp_path, field, replacement, message
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    report = make_final_report(tmp_path)
    attempt = write_completed_final_attempt(tmp_path, report)
    attempt[field] = replacement
    write_json(attempt, tmp_path / FINAL_ATTEMPT)

    with pytest.raises(EvidenceError, match=message):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_completed_final_attempt_rejects_unsupported_fields(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    report = make_final_report(tmp_path)
    attempt = write_completed_final_attempt(tmp_path, report)
    attempt["unsupported_claim"] = "unverified"
    write_json(attempt, tmp_path / FINAL_ATTEMPT)

    with pytest.raises(EvidenceError, match="unexpected=.*unsupported_claim"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


@pytest.mark.parametrize("replacement", [True, 1.0])
def test_test_evaluation_count_must_be_an_exact_integer(tmp_path, replacement) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["test_evaluations_run"] = replacement
    write_json(report, path)

    with pytest.raises(EvidenceError, match="exactly one test evaluation"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


@pytest.mark.parametrize("replacement", [False, 1])
def test_frozen_gate_must_record_consumed_test_budget(tmp_path, replacement) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["test_evaluated"] = replacement
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match="test budget was consumed"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_frozen_test_timestamp_must_match_the_final_report(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["test_evaluated_at_utc"] = "2026-01-02T00:00:00Z"
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match="test-consumption timestamp"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_preloaded_test_split_still_checks_ordered_row_ids(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    test = Split(
        "test",
        tuple(
            Example(
                row_id=f"test-{index}",
                text=f"article {index}",
                label=label,
                source_index=index,
            )
            for index, label in enumerate(LABELS)
        ),
    )
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["test_row_ids_sha256"] = test.id_sha256()
    write_json(report, path)

    assert verify_final_report(
        root=tmp_path, validation_labels=LABELS, test_split=test
    )["verified"] is True

    reordered = Split("test", tuple(reversed(test.examples)))
    with pytest.raises(EvidenceError, match="row IDs"):
        verify_final_report(
            root=tmp_path, validation_labels=LABELS, test_split=reordered
        )


def test_edited_final_test_number_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["systems"]["tuned"]["metrics_before_temperature"]["macro_f1"] = 0.999
    write_json(report, path)
    with pytest.raises(EvidenceError, match="tuned.before.macro_f1"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_final_report_temperature_must_match_the_validation_gate(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["systems"]["tuned"]["validation_fitted_temperature"] = 2.0
    write_json(report, path)

    with pytest.raises(EvidenceError, match="temperature fitted on validation"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_final_report_temperature_must_be_a_json_number(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["systems"]["base"]["validation_fitted_temperature"] = str(
        report["systems"]["base"]["validation_fitted_temperature"]
    )
    write_json(report, path)

    with pytest.raises(EvidenceError, match="positive finite number"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


@pytest.mark.parametrize(
    ("path", "replacement", "message"),
    [
        (("schema_version",), True, "schema_version"),
        (("test_evaluated",), 1, "test_evaluated"),
        (("model",), "other/model", "model"),
        (("model_revision",), "0" * 40, "model_revision"),
        (("selected_epoch",), 1, "selected_epoch"),
        (("selected_adapter_hashes", "total_bytes"), 0, "selected_adapter_hashes"),
        (("config", "training", "epochs"), 99, "config"),
        (("rows",), len(LABELS) - 1, "row count"),
    ],
)
def test_final_report_provenance_must_match_frozen_evidence(
    tmp_path, path, replacement, message
) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    report_path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(report_path)
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement
    write_json(report, report_path)

    with pytest.raises(EvidenceError, match=message):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_frozen_temperature_is_refitted_from_validation_logits(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "frozen-selection.json"
    frozen = read_json(path)
    frozen["validation"]["base"]["temperature"] = 2.0
    write_json(frozen, path)

    with pytest.raises(EvidenceError, match=r"frozen\.base\.temperature"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_edited_calibration_bin_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    bins = report["systems"]["tuned"]["metrics_after_temperature"]["calibration"]["bins"]
    populated = next(item for item in bins if item["average_confidence"] is not None)
    populated["average_confidence"] += 0.1
    write_json(report, path)

    with pytest.raises(EvidenceError, match=r"tuned\.after\.calibration\.bins"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("macro_f1", 0.5),
        ("accuracy", 0.5),
        ("ece_after_temperature", 0.5),
        ("note", "QLoRA always helps"),
    ],
)
def test_edited_delta_field_is_rejected(tmp_path, field, replacement) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["delta"][field] = replacement
    write_json(report, path)
    with pytest.raises(EvidenceError, match=rf"delta\.{field}"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_unexpected_delta_field_is_rejected(tmp_path) -> None:
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path)
    path = tmp_path / "outputs" / "final-test-report.json"
    report = read_json(path)
    report["delta"]["unsupported_claim"] = 1.0
    write_json(report, path)

    with pytest.raises(EvidenceError, match="delta fields"):
        verify_final_report(root=tmp_path, labels=LABELS, validation_labels=LABELS)


def test_a_negative_result_still_verifies(tmp_path) -> None:
    """If QLoRA loses, the pipeline must report it rather than reject it."""
    make_training_run(tmp_path)
    build_frozen_selection(root=tmp_path, labels=LABELS)
    make_final_report(tmp_path, tuned_margin=-0.5)
    verified = verify_final_report(
        root=tmp_path, labels=LABELS, validation_labels=LABELS
    )
    assert verified["macro_f1_delta"] < 0
    assert json.loads(Path(tmp_path / "outputs" / "final-test-report.json").read_text())[
        "test_evaluations_run"
    ] == 1
