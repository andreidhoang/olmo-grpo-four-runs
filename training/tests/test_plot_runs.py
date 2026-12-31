"""Checks for the plots and reports, on small made-up runs. No GPU or model needed."""

import json
import math
from contextlib import nullcontext
from dataclasses import asdict

import pytest

pytest.importorskip("matplotlib")

from cs336_alignment import plot_runs
from cs336_alignment.grpo_setup import make_config
from cs336_alignment.plot_runs import METRICS, group_runs, label, load_run, summarize_seeds, write_report
from cs336_alignment.run_store import RunStore

REQUIRED = [name for name, (_, _, required) in METRICS.items() if required]


def make_run(root, seed=0, accuracy=(0.0, 0.3), variant="grpo", drop=(), name=None, error=None, **overrides):
    """A 2-step run that validates at steps 0 and 2."""
    overrides = {"num_rollout_steps": 2, "eval_every": 2, **overrides}
    config = asdict(make_config(variant, seed=seed, **overrides))
    store = RunStore("grpo", name or f"{variant}_{seed}_{len(list(root.glob('grpo/*')))}", config, root=root)
    with pytest.raises(type(error)) if error else nullcontext():
        with store:
            for step, value in zip((0, 2), accuracy):
                rows = [{"question": f"q{i}", "ground_truth": "4", "response": f"at step {step}", "category": 3} for i in range(5)]
                store.write_records(f"val_step{step:04d}.jsonl", rows)
                val = {key: value if key == "val/accuracy" else 0.5 for key in METRICS if key.startswith("val/")}
                store.log(step, **{k: v for k, v in val.items() if k not in drop})
            for step in range(2):
                train = {key: float(seed + step) for key in REQUIRED if key.startswith("train/")}
                store.log(step, **{k: v for k, v in train.items() if k not in drop})
            if error:
                raise error
    return load_run(store.path)


def report(root, runs, skipped=()):
    [(name, runs)] = group_runs(runs)[0].items()
    folder = write_report(name, runs, list(skipped), root / "reports")
    return folder, (folder / "report.md").read_text()


def test_only_the_seed_may_differ_within_an_experiment(tmp_path):
    runs = [make_run(tmp_path, seed=1), make_run(tmp_path, seed=0), make_run(tmp_path, seed=0, learning_rate=3e-5),
            make_run(tmp_path, seed=0, variant="dr_grpo")]
    groups, skipped = group_runs(runs)
    assert [[run.config["seed"] for run in group] for group in groups.values()] == [[0, 1], [0], [0]]
    assert not skipped


def test_label_names_changed_settings_but_not_machine_paths():
    config = asdict(make_config("grpo", learning_rate=3e-5, seed=7, policy_device="cuda:1"))
    config["model"] = "/root/elsewhere/" + config["model"].split("/")[-1]
    assert label(config) == "grpo learning_rate=3e-05"
    assert label(asdict(make_config("dr_grpo"))) == "dr_grpo"


def test_failed_and_repeated_runs_are_left_out_and_reported(tmp_path):
    failed = make_run(tmp_path, seed=0, error=RuntimeError("boom"))
    first, second = make_run(tmp_path, seed=1), make_run(tmp_path, seed=1)
    first.manifest["started"], second.manifest["started"] = "2026-01-01", "2026-01-02"
    groups, skipped = group_runs([failed, second, first])
    assert groups == {"grpo num_rollout_steps=2 eval_every=2": [second]}
    assert len(skipped) == 2 and any("boom" in reason for reason in skipped)
    assert any(first.path.name in reason for reason in skipped)


def test_mean_uses_only_steps_that_every_seed_has(tmp_path):
    a, b = make_run(tmp_path, seed=0), make_run(tmp_path, seed=1)
    a.metrics["val/accuracy"] = {0: 0.0, 10: 0.2, 20: 0.4}
    b.metrics["val/accuracy"] = {0: 0.1, 10: 0.4}
    assert summarize_seeds([a, b], "val/accuracy") == [
        (0, pytest.approx(0.05), 0.0, 0.1), (10, pytest.approx(0.3), 0.2, 0.4)
    ]


def test_lines_break_where_a_step_has_no_value():
    ax = plot_runs.plt.figure().subplots()
    plot_runs.draw_line(ax, {0: 1.0, 1: 2.0, 3: 4.0}, spacing=1)
    plot_runs.draw_line(ax, {0: 1.0, 10: 2.0}, spacing=10)
    gap, full = ax.get_lines()
    assert list(gap.get_xdata()) == [0, 1, 2, 3] and math.isnan(gap.get_ydata()[2]) and gap.get_marker() == "."
    assert list(full.get_xdata()) == [0, 10] and full.get_marker() == "None"
    plot_runs.plt.close("all")


@pytest.mark.parametrize("name", ["grpo", "offpolicy_clip " + " ".join(f"setting_{i}=12345" for i in range(9))])
def test_text_stays_inside_the_image(tmp_path, monkeypatch, name):
    figures = []
    monkeypatch.setattr(plot_runs.plt, "close", figures.append)
    plot_runs.plot_metric([make_run(tmp_path, seed=i) for i in range(4)], "val/accuracy", name, tmp_path / "x.png")
    [fig] = figures
    right = fig.bbox.width
    texts = [*fig.texts, fig.axes[0].title, fig.axes[0]._left_title]
    assert all(text.get_window_extent().x1 <= right for text in texts)
    assert "Band: min to max" in fig.axes[0].get_title(loc="left")


def test_loading_ignores_a_cut_last_line_and_nan_but_not_other_damage(tmp_path):
    path = make_run(tmp_path).path
    good = '{"step": 0, "train/loss": 1.0}\n{"step": 1, "train/loss": NaN}\n'
    (path / "metrics.jsonl").write_text(good + '{"step": 2, "train/lo')
    assert load_run(path).metrics == {"train/loss": {0: 1.0}}
    (path / "metrics.jsonl").write_text('{"step": 0, "tr\n' + good)
    with pytest.raises(ValueError, match="metrics.jsonl:1"):
        load_run(path)


@pytest.mark.parametrize("last, verdict", [((0.2, 0.3), "reaches"), ((0.2, 0.28), "is below")])
def test_report_compares_the_mean_final_accuracy_with_the_target(tmp_path, last, verdict):
    folder, text = report(tmp_path, [make_run(tmp_path, seed=i, accuracy=(0.9, x)) for i, x in enumerate(last)])
    assert f"Final accuracy {sum(last) / 2:.1%}" in text and f"This {verdict} the handout's 25%" in text
    assert "asks for 4 seeds, and this has 2" in text
    assert "Check these" not in text
    for metric in REQUIRED:
        file = folder / f"{metric.replace('/', '_')}.png"
        assert file.read_bytes().startswith(b"\x89PNG") and f"({file.name})" in text


def test_an_unfinished_seed_gives_no_final_result(tmp_path):
    done, live = make_run(tmp_path, seed=0), make_run(tmp_path, seed=1, accuracy=(0.9,))
    live.manifest["status"] = "running"
    text = report(tmp_path, [done, live])[1]
    assert "No final result yet.** Not finished: seed 1." in text and "Final accuracy" not in text


def test_report_warns_about_missing_metrics_and_changed_code(tmp_path):
    runs = [make_run(tmp_path, seed=i, drop=["train/token_entropy"], variant="offpolicy_clip") for i in range(2)]
    runs[1].manifest["code_sha256"] = {**runs[1].manifest["code_sha256"], "grpo.py": "different"}
    text = report(tmp_path, runs)[1]
    assert "`train/token_entropy`" in text and "`train/clip_fraction`" in text
    assert "Changed: grpo.py." in text


def test_examples_pair_the_same_questions_before_and_after(tmp_path):
    text = report(tmp_path, [make_run(tmp_path)])[1]
    for i in range(3):
        section = text.split(f"**q{i}**")[1]
        assert section.index("at step 0") < section.index("at step 2")
    assert "**q3**" not in text


def test_a_run_with_no_data_yet_does_not_crash(tmp_path):
    run = make_run(tmp_path)
    run.metrics, run.manifest["status"] = {}, "running"
    assert "none yet" in report(tmp_path, [run])[1]


def test_command_line_reads_run_folders(tmp_path, capsys):
    run = make_run(tmp_path)
    plot_runs.main([str(run.path), "--out", str(tmp_path / "out")])
    assert json.loads((run.path / "manifest.json").read_text())["status"] == "finished"
    assert len(list((tmp_path / "out").glob("*/report.md"))) == 1 and "1 seed(s)" in capsys.readouterr().out
