from __future__ import annotations

import json
import sys

import pytest

from loraforge import cli
from loraforge.config import default_config
from loraforge.data import DatasetBundle, Example, Split
from loraforge.intervals import INTERVALS_REPORT
from loraforge.provenance import EvidenceError


def one_row_split(name: str, label: int) -> Split:
    return Split(
        name,
        (Example(row_id=f"{name}-row", text=f"{name} article", label=label, source_index=0),),
    )


def write_report_markers(root, *, with_test: bool, test_budget: int = 1) -> None:
    outputs = root / "outputs"
    outputs.mkdir()
    config = default_config().to_dict()
    config["test_evaluations_allowed"] = test_budget
    (outputs / "training-report.json").write_text(
        json.dumps({"config": config}), encoding="utf-8"
    )
    if with_test:
        (outputs / "final-test-report.json").write_text("{}", encoding="utf-8")
        (root / INTERVALS_REPORT).write_text("{}", encoding="utf-8")


def test_verify_loads_the_pinned_dataset_once_for_every_report(
    tmp_path, monkeypatch, capsys
) -> None:
    write_report_markers(tmp_path, with_test=True)
    bundle = DatasetBundle(
        train=one_row_split("train", 0),
        validation=one_row_split("validation", 1),
        test=one_row_split("test", 2),
    )
    loads = []
    received = {}

    def fake_load_dataset(*, allow_test, config):
        loads.append((allow_test, config))
        return bundle

    def fake_training(report, *, root, labels, verify_adapters):
        received["training"] = (root, labels, verify_adapters)
        return {"epoch": 2}

    def fake_final(*, root, validation_labels, test_split):
        received["final"] = (root, validation_labels, test_split)
        return {"verified": True}

    def fake_intervals(*, root, labels):
        received["intervals"] = (root, labels)
        return {"verified": True}

    monkeypatch.setattr(cli, "load_dataset", fake_load_dataset)
    monkeypatch.setattr("loraforge.selection.verify_training_report", fake_training)
    monkeypatch.setattr("loraforge.final_test.verify_final_report", fake_final)
    monkeypatch.setattr("loraforge.intervals.verify_intervals", fake_intervals)
    monkeypatch.setattr(
        sys, "argv", ["loraforge", "verify", "--root", str(tmp_path), "--reports-only"]
    )

    assert cli.main() == 0
    output = json.loads(capsys.readouterr().out)

    assert len(loads) == 1
    assert loads[0][0] is True
    assert received["training"] == (tmp_path, [1], False)
    assert received["final"] == (tmp_path, [1], bundle.test)
    assert received["intervals"] == (tmp_path, [2])
    assert set(output) == {"training_report", "final_test_report", "test_intervals"}


@pytest.mark.parametrize(
    ("command_flags", "test_budget", "with_test"),
    [(["--training-only"], 1, True), (["--training-only"], 0, True), ([], 0, False)],
)
def test_verification_keeps_the_test_split_locked(
    tmp_path, monkeypatch, capsys, command_flags, test_budget, with_test
) -> None:
    write_report_markers(tmp_path, with_test=with_test, test_budget=test_budget)
    bundle = DatasetBundle(
        train=one_row_split("train", 0),
        validation=one_row_split("validation", 1),
    )
    allowed = []

    def fake_load_dataset(*, allow_test, config):
        allowed.append(allow_test)
        if not with_test:
            # Artifacts arriving after the scope was chosen must not trigger a
            # second, standalone verifier that can load publisher test.
            (tmp_path / "outputs/final-test-report.json").write_text("{}", encoding="utf-8")
            (tmp_path / INTERVALS_REPORT).write_text("{}", encoding="utf-8")
        return bundle

    monkeypatch.setattr(cli, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        "loraforge.selection.verify_training_report",
        lambda report, *, root, labels, verify_adapters: {"epoch": 1},
    )
    monkeypatch.setattr(
        "loraforge.final_test.verify_final_report",
        lambda **kwargs: pytest.fail("training-only verification reached final evidence"),
    )
    monkeypatch.setattr(
        "loraforge.intervals.verify_intervals",
        lambda **kwargs: pytest.fail("training-only verification reached test intervals"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["loraforge", "verify", "--root", str(tmp_path), *command_flags],
    )

    assert cli.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert allowed == [False]
    assert output == {
        "training_report": {
            "verified": True,
            "selected_epoch": 1,
            "adapter_files_verified": True,
        }
    }


@pytest.mark.parametrize("test_artifact", ["outputs/final-test-report.json", INTERVALS_REPORT])
def test_verify_rejects_test_artifacts_for_validation_only_runs(
    tmp_path, monkeypatch, test_artifact
) -> None:
    write_report_markers(tmp_path, with_test=False, test_budget=0)
    (tmp_path / test_artifact).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "load_dataset",
        lambda **kwargs: pytest.fail("validation-only run reached dataset loading"),
    )
    monkeypatch.setattr(
        sys, "argv", ["loraforge", "verify", "--root", str(tmp_path), "--reports-only"]
    )

    with pytest.raises(EvidenceError, match="validation-only.*--training-only"):
        cli.main()


def test_verify_rejects_a_malformed_embedded_config_before_loading_data(
    tmp_path, monkeypatch
) -> None:
    write_report_markers(tmp_path, with_test=False)
    path = tmp_path / "outputs" / "training-report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["config"]["training"]["epochs"] = True
    path.write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "load_dataset",
        lambda **kwargs: pytest.fail("malformed config reached dataset loading"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["loraforge", "verify", "--root", str(tmp_path), "--training-only"],
    )

    with pytest.raises(EvidenceError, match="typed experiment schema"):
        cli.main()


def test_train_refuses_stale_outputs_before_loading_data_or_model(
    tmp_path, monkeypatch
) -> None:
    stale = tmp_path / "adapters" / "epoch-1"
    stale.mkdir(parents=True)
    monkeypatch.setattr(
        cli,
        "load_dataset",
        lambda **kwargs: pytest.fail("stale outputs reached dataset loading"),
    )
    monkeypatch.setattr(
        "loraforge.modeling.load_quantized_base",
        lambda config: pytest.fail("stale outputs reached model loading"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["loraforge", "train", "--root", str(tmp_path)],
    )

    with pytest.raises(EvidenceError, match="adapters/epoch-1"):
        cli.main()
