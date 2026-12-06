"""Tests for the experiment runner when results go to an output folder.

Unit: src/pipeline/run.py::run, and the command line scripts/run_experiment.py that calls it.

Whenever results are written to an output folder (the `out` argument / `--out` option, or the
environment variable BFT_OUTPUT_DIR already set when `run` is called), the figures stage must not
run: it would redraw the figures of the repository from the bundles of that folder. Every other
selected stage still runs, and one line says that the figures stage is skipped, printed only when
that stage was selected.

Every stage the runner can start is replaced by a recorder, so no model, dataset or bundle is
touched. `run` sets BFT_OUTPUT_DIR and BFT_NOCACHE in os.environ for the rest of the process; each
test starts with both unset and ends with both restored.
"""

import importlib.util
import os
from pathlib import Path

import pytest

import src.pipeline.bundle_stages as bundle_stages
import src.pipeline.run as runmod
from src.pipeline.experiment import output_root
from src.pipeline.run import MODEL_STAGES, run

REPO = Path(__file__).resolve().parents[1]
SKIP_NOTICE = "the figures stage is skipped"
ENV_VARS = ("BFT_OUTPUT_DIR", "BFT_NOCACHE")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """BFT_OUTPUT_DIR and BFT_NOCACHE are unset when a test starts and restored when it ends.

    Setting each variable before deleting it makes the monkeypatch record its original state,
    so a value that `run` sets during the test is undone at teardown.
    """
    saved = {name: os.environ.get(name) for name in ENV_VARS}
    for name in ENV_VARS:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture
def recorder(monkeypatch):
    """Replace every stage the runner can start by a recorder.

    Returns the list of calls; each call is a tuple whose last entry is the output root that the
    stage would have written to (BFT_OUTPUT_DIR at the time of the call, else the repository).
    """
    calls = []

    def model_stages(name, stages, seed, force):
        calls.append(("model", name, list(stages), output_root()))
        return []

    def stats(name):
        calls.append(("stats", name, output_root()))
        return []

    def figures(written):
        calls.append(("figures", output_root()))

    monkeypatch.setattr(runmod, "_run_model_stages", model_stages)
    monkeypatch.setattr(bundle_stages, "stage_stats", stats)
    monkeypatch.setattr(bundle_stages, "stage_figures", figures)
    return calls


def _kinds(calls):
    return [call[0] for call in calls]


def _load_cli():
    """scripts/run_experiment.py as a module, without running its __main__ block."""
    spec = importlib.util.spec_from_file_location(
        "_run_experiment_cli", REPO / "scripts" / "run_experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── out given: figures never runs, the rest does ─────────────────────────────


def test_out_skips_figures_of_the_default_run_and_runs_every_other_stage(
    recorder, tmp_path, capsys
):
    """With out and no stage selection, every model stage and stats run, figures does not; the
    stages see the output folder as their root, and the skip is announced once."""
    run("mlp_digit", out=tmp_path)
    assert recorder == [
        ("model", "mlp_digit", list(MODEL_STAGES), tmp_path),
        ("stats", "mlp_digit", tmp_path),
    ]
    assert os.environ["BFT_OUTPUT_DIR"] == str(tmp_path)
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


def test_out_skips_figures_asked_for_by_name(recorder, tmp_path, capsys):
    """With out, stages=['figures'] runs nothing at all, and the skip is announced once."""
    run("mlp_even_odd", stages=["figures"], out=tmp_path)
    assert recorder == []
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


def test_out_skips_figures_but_runs_stats_named_with_it(recorder, tmp_path, capsys):
    """With out, stages=['stats', 'figures'] runs stats only."""
    run("cnn_cifar", stages=["stats", "figures"], out=tmp_path)
    assert recorder == [("stats", "cnn_cifar", tmp_path)]
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


@pytest.mark.parametrize("start", ["pruning", "stats", "figures"])
def test_out_skips_figures_reached_through_start(recorder, tmp_path, capsys, start):
    """With out, a start stage that includes figures runs every later stage except figures."""
    run("mlp_even_odd", start=start, out=tmp_path)
    expected = {"pruning": ["model", "stats"], "stats": ["stats"], "figures": []}[start]
    assert _kinds(recorder) == expected
    if start == "pruning":
        assert recorder[0][2] == ["pruning", "separability"]
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


def test_out_with_figures_false_prints_no_notice(recorder, tmp_path, capsys):
    """With out and figures=False the other stages run and nothing about skipping is printed
    (figures was not selected)."""
    run("mlp_even_odd", stages=["trace", "stats", "figures"], out=tmp_path, figures=False)
    assert _kinds(recorder) == ["model", "stats"]
    assert recorder[0][2] == ["trace"]
    assert SKIP_NOTICE not in capsys.readouterr().out


def test_out_without_figures_selected_prints_no_notice(recorder, tmp_path, capsys):
    """With out and stages=['stats'] (figures not selected) stats runs and nothing about
    skipping is printed."""
    run("mlp_even_odd", stages=["stats"], out=tmp_path)
    assert recorder == [("stats", "mlp_even_odd", tmp_path)]
    assert SKIP_NOTICE not in capsys.readouterr().out


def test_no_cache_and_out_set_both_variables(recorder, tmp_path):
    """no_cache sets BFT_NOCACHE=1 and out sets BFT_OUTPUT_DIR for the stages that run."""
    run("mlp_digit", stages=["stats"], out=tmp_path, no_cache=True)
    assert os.environ["BFT_NOCACHE"] == "1"
    assert os.environ["BFT_OUTPUT_DIR"] == str(tmp_path)


# ── BFT_OUTPUT_DIR set before the call ───────────────────────────────────────


def test_output_dir_from_the_environment_skips_figures(recorder, tmp_path, monkeypatch, capsys):
    """BFT_OUTPUT_DIR set before the call, without out: figures is not called, the other
    selected stages run under that folder, and the skip is announced once."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))
    run("mlp_even_odd", stages=["validation", "stats", "figures"])
    assert recorder == [
        ("model", "mlp_even_odd", ["validation"], tmp_path),
        ("stats", "mlp_even_odd", tmp_path),
    ]
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


def test_an_earlier_call_with_out_leaves_the_folder_set_for_the_next_call(
    recorder, tmp_path, capsys
):
    """Two calls in one process, the first with out, the second without: run leaves
    BFT_OUTPUT_DIR set, so the second call also skips figures and its stages write under the
    folder of the first call, not into the repository."""
    run("mlp_even_odd", stages=["stats", "figures"], out=tmp_path)
    first = list(recorder)
    recorder.clear()
    capsys.readouterr()

    run("mlp_digit", stages=["stats", "figures"])
    assert first == [("stats", "mlp_even_odd", tmp_path)]
    assert recorder == [("stats", "mlp_digit", tmp_path)]
    assert os.environ["BFT_OUTPUT_DIR"] == str(tmp_path)
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


# ── no output folder: figures runs as selected ───────────────────────────────


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, ["model", "stats", "figures"]),
        ({"stages": ["figures"]}, ["figures"]),
        ({"stages": ["stats", "figures"]}, ["stats", "figures"]),
        ({"start": "separability"}, ["model", "stats", "figures"]),
        ({"figures": False}, ["model", "stats"]),
    ],
)
def test_without_output_folder_figures_runs_as_selected(recorder, capsys, kwargs, expected):
    """Neither out nor BFT_OUTPUT_DIR: figures runs exactly when selected, the stages write
    into the repository, and nothing about skipping is printed."""
    run("mlp_even_odd", **kwargs)
    assert _kinds(recorder) == expected
    assert all(call[-1] == output_root() for call in recorder)
    assert "BFT_OUTPUT_DIR" not in os.environ
    assert SKIP_NOTICE not in capsys.readouterr().out


# ── the command line ─────────────────────────────────────────────────────────


def test_cli_out_is_passed_and_figures_is_not_reached(recorder, tmp_path, capsys):
    """run_experiment.py <exp> --stages stats,figures --out DIR passes the folder to the runner
    (stats runs under DIR) and does not reach the figures stage."""
    cli = _load_cli()
    cli.main(["mlp_digit", "--stages", "stats,figures", "--out", str(tmp_path)])
    assert recorder == [("stats", "mlp_digit", tmp_path)]
    assert os.environ["BFT_OUTPUT_DIR"] == str(tmp_path)
    assert capsys.readouterr().out.count(SKIP_NOTICE) == 1


def test_cli_without_out_reaches_figures(recorder, capsys):
    """run_experiment.py <exp> --stages stats,figures without --out runs both stages."""
    cli = _load_cli()
    cli.main(["mlp_digit", "--stages", "stats,figures"])
    assert _kinds(recorder) == ["stats", "figures"]
    assert SKIP_NOTICE not in capsys.readouterr().out
