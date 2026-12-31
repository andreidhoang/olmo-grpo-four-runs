"""Plot GRPO runs and write a report for each experiment. Runs on the Mac, without a GPU.

python -m cs336_alignment.plot_runs                     every run in runs/grpo
python -m cs336_alignment.plot_runs runs/grpo/2026*     only these runs

Runs that differ only in their seed are one experiment. Needs matplotlib.
"""

import argparse
import json
import math
import re
import textwrap
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from cs336_alignment.grpo_setup import make_config
from cs336_alignment.run_store import ROOT

TARGET_ACCURACY = 0.25
NOT_A_SETTING = {"seed", "policy_device", "server_gpu"}
PATHS = {"model", "train_path", "val_path"}

# metric: (title, is a fraction, does the handout ask for it)
METRICS = {
    "val/accuracy": ("Validation accuracy", True, True),
    "val/format_rate": ("Validation format reward", True, True),
    "val/mean_tokens": ("Validation response length (tokens)", False, True),
    "train/reward_mean": ("Training reward", True, True),
    "train/format_reward_mean": ("Training format reward", True, True),
    "train/loss": ("Loss", False, True),
    "train/grad_norm": ("Gradient norm, before clipping", False, True),
    "train/token_entropy": ("Token entropy (nats), trained responses only", False, True),
    "train/clip_fraction": ("Clip fraction", True, False),
    "val/number_match_rate": ("Validation: right number in any format", True, False),
    "train/trained_fraction": ("Share of responses with a non-zero advantage", True, False),
}

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e3e3e3"


@dataclass
class Run:
    path: Path
    manifest: dict
    metrics: dict[str, dict[int, float]]

    @property
    def config(self) -> dict:
        return self.manifest["config"]

    @property
    def last_val_step(self) -> int | None:
        return max(self.metrics.get("val/accuracy", {}), default=None)

    @property
    def complete(self) -> bool:
        return self.manifest["status"] == "finished" and self.last_val_step == self.config["num_rollout_steps"]


def load_run(path: Path) -> Run:
    """Read one run folder. A half-written last line, from copying a live run, is ignored."""
    metrics = defaultdict(dict)
    file = path / "metrics.jsonl"
    lines = file.read_text().splitlines() if file.exists() else []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                break
            raise ValueError(f"{file}:{number} is not valid JSON") from None
        for name, value in row.items():
            if name in METRICS and value is not None and math.isfinite(value):
                metrics[name][row["step"]] = value
    return Run(path, json.loads((path / "manifest.json").read_text()), dict(metrics))


def settings(config: dict) -> dict:
    """The config without the seed and devices. Paths differ between machines, so only their names count."""
    return {k: Path(v).name if k in PATHS else v for k, v in config.items() if k not in NOT_A_SETTING}


def label(config: dict) -> str:
    """The variant, then every setting that differs from its default."""
    default = settings(asdict(make_config(config["variant"])))
    changed = [f"{name}={value}" for name, value in settings(config).items() if value != default.get(name)]
    return " ".join([config["variant"], *changed])


def group_runs(runs: list[Run]) -> tuple[dict[str, list[Run]], list[str]]:
    """Return the runs of each experiment, one per seed, and why any run was left out."""
    groups, skipped = defaultdict(dict), []
    for run in sorted(runs, key=lambda run: run.manifest["started"]):
        if run.manifest["status"] == "failed":
            skipped.append(f"`{run.path.name}`: failed with {run.manifest.get('error')}")
            continue
        seeds = groups[label(run.config)]
        older = seeds.get(run.config["seed"])
        if older:
            skipped.append(f"`{older.path.name}`: replaced by a later run with the same seed")
        seeds[run.config["seed"]] = run
    return {name: [seeds[seed] for seed in sorted(seeds)] for name, seeds in groups.items()}, skipped


def summarize_seeds(runs: list[Run], metric: str) -> list[tuple[int, float, float, float]]:
    """(step, mean, min, max) at the steps where every run has a value, so all points average the same seeds."""
    series = [run.metrics.get(metric, {}) for run in runs]
    rows = []
    for step in sorted(set.intersection(*map(set, series))):
        values = [points[step] for points in series]
        rows.append((step, sum(values) / len(values), min(values), max(values)))
    return rows


def draw_line(ax, points: dict[int, float], spacing: int, **style) -> None:
    """Draw a line that breaks where a step has no value. Points next to a break get a marker, or they would vanish."""
    steps = sorted({*range(min(points), max(points) + 1, spacing), *points})
    has_gap = len(points) == 1 or len(steps) > len(points)
    ax.plot(steps, [points.get(step, math.nan) for step in steps], color=BLUE, marker="." if has_gap else None, **style)


def plot_metric(runs: list[Run], metric: str, name: str, file: Path) -> None:
    title, is_fraction, _ = METRICS[metric]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=160, layout="constrained")
    spacing = runs[0].config["eval_every"] if metric.startswith("val/") else 1
    for run in runs:
        if run.metrics.get(metric):
            draw_line(ax, run.metrics[metric], spacing, alpha=0.4, linewidth=0.9, markersize=4)

    note = "One seed."
    if len(runs) > 1:
        rows = summarize_seeds(runs, metric)
        note = f"Thin lines: {len(runs)} seeds. "
        if rows:
            draw_line(ax, {step: mean for step, mean, _, _ in rows}, spacing, linewidth=2.2, markersize=7)
            band = {step: (low, high) for step, _, low, high in rows}
            steps = sorted({*range(min(band), max(band) + 1, spacing), *band})
            lows, highs = zip(*(band.get(step, (math.nan, math.nan)) for step in steps))
            ax.fill_between(steps, lows, highs, color=BLUE, alpha=0.1, linewidth=0)
            note += "Thick line: mean, where every seed has a value. Band: min to max."
        else:
            note += "No step has a value for every seed, so there is no mean."

    if metric == "val/accuracy":
        ax.axhline(TARGET_ACCURACY, color=MUTED, linewidth=1.2, dashes=(5, 3))
        ax.annotate(
            f"Handout target {TARGET_ACCURACY:.0%}", (0, TARGET_ACCURACY), xycoords=("axes fraction", "data"),
            xytext=(4, 4), textcoords="offset points", color=MUTED, fontsize=8,
        )
    if is_fraction:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(bottom=0)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_title(f"{textwrap.fill(name, 95)}\n{note}", loc="left", color=MUTED, fontsize=7.5)
    ax.set_xlabel("Rollout step", color=MUTED, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(file)
    plt.close(fig)


def results_section(runs: list[Run]) -> list[str]:
    lines = ["| Seed | Last validation step | Accuracy | Format reward | Right number, any format | Mean tokens |"]
    lines.append("|---|---|---|---|---|---|")
    final = []
    for run in runs:
        step = run.last_val_step
        if step is None:
            lines.append(f"| {run.config['seed']} | none yet | | | | |")
            continue
        value = {name: run.metrics.get(f"val/{name}", {}).get(step, math.nan)
                 for name in ("accuracy", "format_rate", "number_match_rate", "mean_tokens")}
        final.append(value["accuracy"])
        lines.append(
            f"| {run.config['seed']} | {step} of {run.config['num_rollout_steps']} | {value['accuracy']:.1%} | "
            f"{value['format_rate']:.1%} | {value['number_match_rate']:.1%} | {value['mean_tokens']:.0f} |"
        )
    lines.append("")
    unfinished = [str(run.config["seed"]) for run in runs if not run.complete]
    if unfinished:
        lines.append(f"**No final result yet.** Not finished: seed {', '.join(unfinished)}.")
        return lines
    mean = sum(final) / len(final)
    verdict = "reaches" if mean >= TARGET_ACCURACY else "is below"
    lines.append(
        f"**Final accuracy {mean:.1%}**, mean of {len(final)} seed{'s' * (len(final) > 1)} "
        f"(lowest {min(final):.1%}, highest {max(final):.1%}). This {verdict} the handout's {TARGET_ACCURACY:.0%}."
    )
    if len(final) < 4:
        lines.append(f"The handout asks for 4 seeds, and this has {len(final)}.")
    return lines


def warnings(runs: list[Run], missing: list[str]) -> list[str]:
    lines = [f"No data for {METRICS[metric][0]} (`{metric}`)." for metric in missing]
    if runs[0].config["importance_reweighting_method"] in ("grpo", "gspo"):
        if not any("train/clip_fraction" in run.metrics for run in runs):
            lines.append("No data for Clip fraction (`train/clip_fraction`), which off-policy clipping needs.")
    hashes = [run.manifest.get("code_sha256", {}) for run in runs]
    # Files that only one version has count as changed too.
    changed = sorted({file for h in hashes for file in h if any(other.get(file) != h[file] for other in hashes)})
    if changed:
        lines.append(f"The seeds did not run the same code. Changed: {', '.join(changed)}.")
    return lines


def examples_section(run: Run, count: int) -> list[str]:
    """The first questions, not chosen ones, answered before and after training."""
    steps = sorted(run.metrics.get("val/accuracy", {}))
    if len(steps) < 2:
        return []
    before, after = (
        [json.loads(line) for line in (run.path / f"val_step{step:04d}.jsonl").read_text().splitlines()[:count]]
        for step in (steps[0], steps[-1])
    )
    lines = [f"## Answers before and after training, seed {run.config['seed']}", ""]
    lines += [f"The first {len(before)} validation questions, not selected.", ""]
    for old, new in zip(before, after, strict=True):
        lines += [f"**{old['question']}** Correct answer: {old['ground_truth']}", ""]
        for step, row in ((steps[0], old), (steps[-1], new)):
            fence = "`" * max(3, 1 + max(map(len, re.findall("`+", row["response"])), default=0))
            grade = {1: "correct", 2: "right format, wrong answer", 3: "wrong format"}[row["category"]]
            lines += [f"Step {step}, {grade}:", "", f"{fence}text", row["response"].strip(), fence, ""]
    return lines


def write_report(name: str, runs: list[Run], skipped: list[str], out: Path, n_examples: int = 3) -> Path:
    """Write report.md and one PNG per metric. Returns the folder."""
    folder = out / re.sub(r"[^\w.=-]+", "_", name)
    folder.mkdir(parents=True, exist_ok=True)
    present = [metric for metric in METRICS if any(metric in run.metrics for run in runs)]
    missing = [metric for metric, (_, _, required) in METRICS.items() if required and metric not in present]

    lines = [f"# {name}", "", *results_section(runs), ""]
    problems = warnings(runs, missing)
    if problems:
        lines += ["## Check these", "", *(f"- {problem}" for problem in problems), ""]
    lines += ["## Plots", ""]
    for metric in present:
        file = folder / f"{metric.replace('/', '_')}.png"
        plot_metric(runs, metric, name, file)
        lines += [f"![{METRICS[metric][0]}]({file.name})", ""]
    lines += examples_section(runs[0], n_examples)
    lines += ["## Runs", "", *(f"- seed {run.config['seed']}: `{run.path.name}`" for run in runs), ""]
    if skipped:
        lines += ["Left out, from any experiment:", "", *(f"- {reason}" for reason in skipped), ""]
    (folder / "report.md").write_text("\n".join(lines))
    return folder


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="run folders, default: everything in runs/grpo")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/reports")
    parser.add_argument("--examples", type=int, default=3, help="questions to show before and after training")
    args = parser.parse_args(argv)

    paths = args.runs or sorted(path.parent for path in (ROOT / "runs/grpo").glob("*/manifest.json"))
    if not paths:
        parser.exit(1, "No runs found in runs/grpo\n")
    groups, skipped = group_runs([load_run(path) for path in paths])
    for reason in skipped:
        print(f"Left out {reason}")
    for name, runs in groups.items():
        print(f"{name}: {len(runs)} seed(s) -> {write_report(name, runs, skipped, args.out, args.examples)}/report.md")


if __name__ == "__main__":
    main()
