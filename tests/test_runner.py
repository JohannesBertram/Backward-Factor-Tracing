"""Tests for the experiment runner (stage selection, `run()`, the command line of
scripts/run_experiment.py), figdata save/load, and two script helpers.

Expected values come from the stage order and options of the runner as the README documents
them and from the docstrings and messages of src/export/figdata.py,
scripts/build_pruning_bundle.py::find_source and scripts/compute_checklist_stats.py::load_soft.

No test needs a model, a dataset or a GPU: the model stages and the bundle stages are replaced
by recorders wherever a test only checks which stages a call would run.
"""

import ast
import importlib.util
import json
import os
from pathlib import Path

import pytest

import src.pipeline.bundle_stages as bundle_stages
import src.pipeline.run as runmod
from src.export import figdata
from src.pipeline.run import BUNDLE_STAGES, MODEL_STAGES, ORDER, run, select_stages

REPO = Path(__file__).resolve().parents[1]

# the stage order of a run
EXPECTED_ORDER = [
    "model",
    "collect",
    "trace",
    "export_circuits",
    "fingerprints",
    "export_fingerprints",
    "rank_check",
    "validation",
    "pruning",
    "separability",
    "stats",
    "figures",
]


def _load_script(name):
    """Import scripts/<name>.py as a module without running its __main__ block."""
    spec = importlib.util.spec_from_file_location(f"_test_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def recorder(monkeypatch):
    """Replace every stage the runner can start by a recorder; returns the list of calls."""
    calls = []
    monkeypatch.setattr(
        runmod,
        "_run_model_stages",
        lambda name, stages, seed, force: calls.append(("model", name, list(stages))) or [],
    )
    monkeypatch.setattr(
        bundle_stages, "stage_stats", lambda name: calls.append(("stats", name)) or []
    )
    monkeypatch.setattr(
        bundle_stages, "stage_figures", lambda written: calls.append(("figures",)) or None
    )
    # run() sets these for the rest of the process; register them so teardown restores them, and
    # leave them unset during the test (a set BFT_OUTPUT_DIR makes run() skip the figures stage)
    monkeypatch.setenv("BFT_OUTPUT_DIR", "unused")
    monkeypatch.setenv("BFT_NOCACHE", "0")
    monkeypatch.delenv("BFT_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("BFT_NOCACHE", raising=False)
    return calls


# ── select_stages ────────────────────────────────────────────────────────────


def test_order_is_model_then_bundle_stages():
    """Must hold: `ORDER` is `MODEL_STAGES + BUNDLE_STAGES`, in the documented stage order."""
    assert list(ORDER) == list(MODEL_STAGES) + list(BUNDLE_STAGES)
    assert list(ORDER) == EXPECTED_ORDER


def test_select_stages_default_runs_every_stage_in_order():
    """Must hold: without --stages and --from every stage runs (in ORDER)."""
    assert select_stages() == EXPECTED_ORDER
    assert select_stages(None, None, True) == EXPECTED_ORDER


def test_select_stages_keeps_running_order_not_request_order():
    """select_stages docstring: the stages of a run, in running order, whatever order they are named in."""
    assert select_stages(["figures", "trace", "model"]) == ["model", "trace", "figures"]


@pytest.mark.parametrize("start", EXPECTED_ORDER)
def test_select_stages_from_runs_that_stage_and_every_later_one(start):
    """Parameters: `--from` runs this stage and every later one."""
    i = EXPECTED_ORDER.index(start)
    assert select_stages(start=start) == EXPECTED_ORDER[i:]


def test_select_stages_figures_false_drops_only_figures():
    """Parameters: `--no-figures` skips the figures stage (figures=False drops it, nothing else)."""
    assert select_stages(figures=False) == EXPECTED_ORDER[:-1]
    assert select_stages(["stats", "figures"], figures=False) == ["stats"]
    assert select_stages(start="separability", figures=False) == ["separability", "stats"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stages": ["unknown_stage"]},
        {"stages": ["stats", "unknown_stage"]},
        {"start": "unknown_stage"},
        {"stages": ["no_such_stage"]},
    ],
)
def test_select_stages_unknown_stage_raises(kwargs):
    """Must hold: a stage name not in ORDER raises ValueError ("unknown stage")."""
    with pytest.raises(ValueError, match="unknown stage"):
        select_stages(**kwargs)


# ── run ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stages": ["unknown_stage"]},
        {"stages": ["model", "unknown_stage"]},
        {"start": "unknown_stage"},
        {"force": ["unknown_stage"]},
    ],
)
def test_run_unknown_stage_fails_before_any_stage(recorder, kwargs):
    """Must hold: an unknown stage name (in stages, start or force) fails before any stage runs."""
    with pytest.raises(ValueError, match="unknown stage"):
        run("mlp_even_odd", **kwargs)
    assert recorder == []


def test_run_unknown_experiment_fails_before_any_stage(recorder):
    """Must hold: an unknown experiment name fails before any stage runs."""
    with pytest.raises(ValueError, match="unknown experiment"):
        run("no_such_experiment", stages=["model", "stats"])
    assert recorder == []


def test_run_default_runs_every_stage(recorder):
    """Must hold: without stages and start every stage runs: all model stages, stats, figures."""
    run("mlp_digit")
    assert recorder == [
        ("model", "mlp_digit", EXPECTED_ORDER[:-2]),
        ("stats", "mlp_digit"),
        ("figures",),
    ]


def test_run_from_and_no_figures(recorder):
    """Parameters: --from runs that stage and every later one; figures=False drops figures."""
    run("cnn_cifar", start="pruning", figures=False)
    assert recorder == [("model", "cnn_cifar", ["pruning", "separability"]), ("stats", "cnn_cifar")]


def test_run_stats_only_needs_no_model(recorder):
    """Module docstring: the bundle stages run without the model stages."""
    run("vit_mnist", stages=["stats"])
    assert recorder == [("stats", "vit_mnist")]


def test_stats_run_writes_under_out_and_nothing_to_logs_runs(tmp_path, monkeypatch):
    """Must hold: a run writes nothing to `logs/runs/`; with `out` bundles go under it.

    The stats stage reads bundles only, so it runs here without torch; with an empty `out` its
    source bundles are missing and it writes a stats bundle without those metrics.
    """
    monkeypatch.setenv("BFT_OUTPUT_DIR", "unused")  # restored after run() overwrites it
    monkeypatch.setenv("BFT_NOCACHE", "0")
    repo_runs = REPO / "logs" / "runs"
    before = (
        sorted(p.relative_to(REPO) for p in repo_runs.rglob("*")) if repo_runs.exists() else None
    )
    repo_stats = REPO / "figures" / "figdata" / "mlp_even_odd_stats.npz"
    repo_stats_mtime = repo_stats.stat().st_mtime if repo_stats.exists() else None

    written = run("mlp_even_odd", stages=["stats"], out=tmp_path, figures=False)

    assert written == ["mlp_even_odd_stats"]
    assert (tmp_path / "figdata" / "mlp_even_odd_stats.npz").exists()
    after = (
        sorted(p.relative_to(REPO) for p in repo_runs.rglob("*")) if repo_runs.exists() else None
    )
    assert after == before
    assert not (tmp_path / "logs").exists()
    if repo_stats_mtime is not None:
        assert repo_stats.stat().st_mtime == repo_stats_mtime


# ── scripts/run_experiment.py::main ──────────────────────────────────────────


@pytest.fixture(scope="module")
def run_experiment():
    return _load_script("run_experiment")


@pytest.mark.parametrize("option", [["--no-such-option"]])
def test_main_unknown_option_fails_before_any_stage(run_experiment, recorder, option, capsys):
    """Must hold: an unknown option exits with an error naming it, before any stage runs."""
    with pytest.raises(SystemExit) as exc:
        run_experiment.main(["mlp_even_odd", "--stages", "stats", *option])
    assert exc.value.code != 0
    assert option[0] in capsys.readouterr().err
    assert recorder == []


@pytest.mark.parametrize("experiment", ["mlp_even_odd", "all"])
def test_main_unknown_stage_fails_before_any_stage(run_experiment, recorder, experiment):
    """Must hold: `--stages` with an unknown stage fails before any stage runs."""
    with pytest.raises(ValueError, match="unknown stage"):
        run_experiment.main([experiment, "--stages", "stats,unknown_stage"])
    assert recorder == []


def test_main_unknown_experiment_fails_before_any_stage(run_experiment, recorder):
    """Must hold: an unknown experiment name fails before any stage runs."""
    with pytest.raises(ValueError, match="unknown experiment"):
        run_experiment.main(["no_such_experiment"])
    assert recorder == []


def test_main_all_runs_each_experiment_with_the_parsed_options(run_experiment, monkeypatch):
    """Parameters: `all` runs the five definitions; --stages, --from, --seed, --force, --no-figures pass through."""
    calls = []
    monkeypatch.setattr(run_experiment, "run", lambda name, **kw: calls.append((name, kw)))
    run_experiment.main(
        ["all", "--from", "validation", "--seed", "3", "--force", "trace,pruning", "--no-figures"]
    )
    assert [name for name, _ in calls] == [
        "mlp_even_odd",
        "mlp_digit",
        "cnn_cifar",
        "vit_mnist",
        "imagenet_cnn",
    ]
    for _, kw in calls:
        assert kw["start"] == "validation"
        assert kw["stages"] is None
        assert kw["seed"] == 3
        assert list(kw["force"]) == ["trace", "pruning"]
        assert kw["figures"] is False


def test_main_defaults(run_experiment, monkeypatch):
    """Parameters: default seed 0, no stage selection (every stage), cache on, figures on."""
    calls = []
    monkeypatch.setattr(run_experiment, "run", lambda name, **kw: calls.append((name, kw)))
    run_experiment.main(["cnn_cifar", "--stages", "stats,figures"])
    ((name, kw),) = calls
    assert name == "cnn_cifar"
    assert kw["stages"] == ["stats", "figures"]
    assert kw["start"] is None
    assert kw["seed"] == 0
    assert kw["no_cache"] is False
    assert list(kw["force"]) == []
    assert kw["figures"] is True


# ── figdata ──────────────────────────────────────────────────────────────────


def test_load_missing_bundle_names_it_and_the_runner(tmp_path):
    """figdata.load: a missing bundle raises FileNotFoundError naming it and scripts/run_experiment.py."""
    with pytest.raises(FileNotFoundError) as exc:
        figdata.load("no_such_bundle", root=tmp_path)
    msg = str(exc.value)
    assert "no_such_bundle" in msg
    assert "scripts/run_experiment.py" in msg


@pytest.mark.parametrize(
    "data, key",
    [
        ({"bad": object()}, "bad"),
        ({"outer": {"inner": object()}}, "outer.inner"),
        ({"items": [1.0, "a", object()]}, "items.2"),
    ],
)
def test_save_rejects_values_outside_the_contract(tmp_path, data, key):
    """figdata contract: anything but arrays/scalars/strings/None/lists/dicts raises TypeError naming the key."""
    with pytest.raises(TypeError) as exc:
        figdata.save("bad_bundle", data, root=tmp_path)
    assert repr(key) in str(exc.value)
    assert not (tmp_path / "bad_bundle.npz").exists()


def test_save_load_round_trip(tmp_path):
    """figdata contract: what goes in a bundle comes back (float64 arrays as float32)."""
    import numpy as np

    x = np.arange(6, dtype=np.float64).reshape(2, 3) / 7
    data = {"x": x, "n": 3, "s": "even", "none": None, "nested": {"labels": ["a", "b"]}}
    figdata.save("rt", data, root=tmp_path)
    back = figdata.load("rt", root=tmp_path)
    assert back["x"].dtype == np.float32
    np.testing.assert_allclose(back["x"], x, rtol=1e-6)
    assert back["n"] == 3 and back["s"] == "even" and back["none"] is None
    assert back["nested"]["labels"] == ["a", "b"]


# ── scripts/build_pruning_bundle.py::find_source ─────────────────────────────


@pytest.fixture
def pruning_script(tmp_path, monkeypatch):
    """The script with its search folders moved under tmp_path (REPO/logs/results, REPO/data/results).

    Importing it imports src.export.bundles (several seconds), so its tests are marked slow.
    """
    module = _load_script("build_pruning_bundle")
    monkeypatch.setattr(module, "REPO", tmp_path)
    for sub in ("logs", "data"):
        (tmp_path / sub / "results").mkdir(parents=True)
    return module


def _write(path, raw, mtime):
    path.write_text(json.dumps(raw))
    os.utime(path, (mtime, mtime))


@pytest.mark.slow
def test_find_source_none_exits_naming_the_pruning_stage(pruning_script):
    """find_source: with no matching JSON it exits with a message naming the pruning stage."""
    with pytest.raises(SystemExit) as exc:
        pruning_script.find_source("nb14_pruning_mlp_digit")
    msg = str(exc.value.code)
    assert "pruning stage" in msg
    assert "nb14_pruning_mlp_digit" in msg


@pytest.mark.slow
def test_find_source_non_cluster_only_exits(pruning_script, tmp_path):
    """find_source: only cluster-mode JSONs count; a smoke-mode one alone still exits."""
    _write(tmp_path / "logs/results/nb14_pruning_mlp_digit.json", {"mode": "smoke"}, 1000)
    with pytest.raises(SystemExit) as exc:
        pruning_script.find_source("nb14_pruning_mlp_digit")
    assert "pruning stage" in str(exc.value.code)


@pytest.mark.slow
@pytest.mark.parametrize("newer", ["logs", "data"])
def test_find_source_newest_cluster_wins(pruning_script, tmp_path, newer):
    """find_source: the newest cluster-mode raw JSON among logs/results and data/results."""
    older = "data" if newer == "logs" else "logs"
    _write(tmp_path / older / "results/x.json", {"mode": "cluster", "tag": older}, 1000)
    _write(tmp_path / newer / "results/x.json", {"mode": "cluster", "tag": newer}, 2000)
    path, raw = pruning_script.find_source("x")
    assert path == tmp_path / newer / "results/x.json"
    assert raw["tag"] == newer


@pytest.mark.slow
def test_find_source_skips_newer_non_cluster(pruning_script, tmp_path):
    """find_source: a newer non-cluster JSON is skipped in favor of an older cluster one."""
    _write(tmp_path / "logs/results/x.json", {"mode": "smoke", "tag": "logs"}, 3000)
    _write(tmp_path / "data/results/x.json", {"mode": "cluster", "tag": "data"}, 1000)
    path, raw = pruning_script.find_source("x")
    assert raw["tag"] == "data"


# ── scripts/compute_checklist_stats.py::load_soft ────────────────────────────


@pytest.fixture
def load_soft():
    """load_soft compiled on its own from the script's source.

    The module runs its whole analysis at import time, so only the function definition is
    executed, with the module's own `figdata` in its namespace.
    """
    source = (REPO / "scripts" / "compute_checklist_stats.py").read_text()
    tree = ast.parse(source)
    (node,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_soft"]
    namespace = {"figdata": figdata}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "compute_checklist_stats.py", "exec"),
        namespace,
    )
    return namespace["load_soft"]


def test_load_soft_missing_returns_none_and_reports(load_soft, tmp_path, monkeypatch, capsys):
    """load_soft: a missing bundle returns None and prints a "[missing] <name>" line."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))
    assert load_soft("no_such_bundle") is None
    assert "[missing] no_such_bundle" in capsys.readouterr().out


def test_load_soft_present_returns_bundle(load_soft, tmp_path, monkeypatch):
    """load_soft: a bundle that exists is returned as figdata.load returns it."""
    import numpy as np

    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))
    figdata.save("present", {"a": np.arange(3), "s": "x"})
    back = load_soft("present")
    assert back["s"] == "x"
    np.testing.assert_array_equal(back["a"], np.arange(3))
