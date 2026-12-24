from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


FRESH_T4_NOTEBOOK = Path("notebooks/loraforge_t4_phase2_fresh.ipynb")


def _code_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "".join(
        line
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for line in cell["source"]
    )


def test_fresh_t4_setup_clones_main_and_preserves_previous_checkout(
    tmp_path, monkeypatch, capsys
) -> None:
    notebook = json.loads(FRESH_T4_NOTEBOOK.read_text(encoding="utf-8"))
    setup = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    source = "".join(setup["source"])
    previous = tmp_path / "loraforge-llm-phase2-run"
    previous.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(previous), *args], text=True
        ).strip()

    git("init", "--initial-branch=main")
    git("config", "user.name", "Notebook Test")
    git("config", "user.email", "notebook@example.invalid")
    git("config", "commit.gpgsign", "false")
    tracked = previous / "revision.txt"
    tracked.write_text("main", encoding="utf-8")
    git("add", tracked.name)
    git("commit", "-m", "main revision")
    main_revision = git("rev-parse", "HEAD")
    git("switch", "-c", "local-experiment")
    tracked.write_text("experiment", encoding="utf-8")
    git("commit", "-am", "experimental revision")
    local_revision = git("rev-parse", "HEAD")
    output = previous / "training-output.json"
    output.write_text("preserve me", encoding="utf-8")

    make_temp_dir = tempfile.mkdtemp
    run = subprocess.run
    installed_in = []

    def make_checkout(*, prefix, dir):
        return make_temp_dir(prefix=prefix, dir=tmp_path)

    def run_setup_command(command, **kwargs):
        if command[:2] == ["git", "clone"]:
            remote = command.index("https://github.com/mghadia1/loraforge-llm.git")
            command = command.copy()
            command[remote] = previous.as_uri()
        if command[:4] == [sys.executable, "-m", "pip", "install"]:
            installed_in.append(kwargs["cwd"])
            return subprocess.CompletedProcess(command, 0)
        return run(command, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "mkdtemp", make_checkout)
    monkeypatch.setattr(subprocess, "run", run_setup_command)
    exec(compile(source, str(FRESH_T4_NOTEBOOK), "exec"), {})

    checkout = Path.cwd()
    assert checkout != previous
    assert installed_in == [checkout]
    cloned_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert cloned_revision == main_revision
    assert main_revision in capsys.readouterr().out
    assert git("rev-parse", "HEAD") == local_revision
    assert output.read_text(encoding="utf-8") == "preserve me"


def test_fresh_t4_training_uses_the_validated_canonical_config() -> None:
    source = _code_source(FRESH_T4_NOTEBOOK)

    assert "RUN_ROOT = Path('runs/phase2-fresh')" in source
    assert "if RUN_ROOT.exists():" in source
    assert (
        "loraforge.cli train --config configs/experiment.json --root {RUN_ROOT}"
        in source
    )
    assert "loraforge.cli freeze-selection --root {RUN_ROOT}" in source
    assert "loraforge.cli verify --root {RUN_ROOT} --training-only" in source
    assert "default_config" not in source
    assert "train_qlora" not in source
