"""Regenerate the final report from the archived Pi and detection measurements."""
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from benchmark_table import BenchmarkTable, split_by_coverage
from evaluator import Evaluator
from score import Scorer
from search import HeuristicBestFirstSearch
from search_space import enumerate_configs, load_space

BENCH = ROOT / "benchmarks"
OUT = ROOT / "results" / "final"
TABLE = BENCH / "pi4b_2gb_reference.csv"


def run_comparisons(directory, cap):
    """Run the shipped baselines and ablations at equal budgets on the measured pool."""
    flags = ["--table", str(TABLE), "--precisions", "fp32", "--max-latency", "500",
             "--budgets", "1", "2", "3", "4", "8", "12", "--seeds", "30"]
    if cap is not None:
        flags.extend(["--max-memory", str(cap)])
    for script, file, extra in [
        ("compare_proxies", "proxies", []),
        ("run_multiseed", "multiseed", ["--heuristic-ablations", "full", "no_resource", "no_capacity"]),
    ]:
        subprocess.run([sys.executable, str(ROOT / "scripts" / (script + ".py")), *flags,
                        *extra, "--out", str(directory / (file + ".csv"))], check=True)


def plot_measurements(frame):
    """Plot all measured deployments; connect thread counts within a model and resolution."""
    fig, ax = plt.subplots(figsize=(6.2, 2.75), layout="constrained")
    for model, color in [("yolov5n", "#146d76"), ("yolov5s", "#a14a20")]:
        for resolution, group in frame[frame.model == model].groupby("resolution"):
            ordered = group.sort_values("threads")
            ax.plot(ordered.latency_median_ms, ordered.accuracy_map50, color=color,
                    marker="o", markersize=4, label=model if resolution == 320 else None)
            ax.annotate(str(resolution), (ordered.latency_median_ms.min(), ordered.accuracy_map50.iloc[0]),
                        xytext=(0, 5), textcoords="offset points", color=color, fontsize=9)
    ax.axvline(500, linestyle="--", color="#525252", label="500 ms ceiling")
    ax.set(xscale="log", xlabel="Median inference latency on Pi 4B (ms, log scale)",
           ylabel="Development mAP@0.5", ylim=(.43,.73))
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(OUT / "deployment.pdf")
    plt.close(fig)


def main():
    """Replay the development search before looking up the frozen choices on holdout."""
    OUT.mkdir(exist_ok=True, parents=True)
    first = pd.read_csv(TABLE).set_index("config_id")
    repeat = pd.read_csv(BENCH / "pi_repeat.csv").set_index("config_id")
    if set(first.index) != set(repeat.index) or len(first) != 18 or len(repeat) != 18 or not first.index.is_unique:
        raise ValueError("Inconsistent hardware grid")
    repeat = repeat.loc[first.index]
    held = json.loads((BENCH / "holdout_accuracy.json").read_text())
    dev_ids = set(json.loads((BENCH / "development_manifest.json").read_text())["image_ids"])
    held_ids = set(json.loads((BENCH / "holdout_manifest.json").read_text())["image_ids"])
    if len(dev_ids) != 100 or len(held_ids) != 100 or dev_ids & held_ids:
        raise ValueError("Invalid image split")
    acc = pd.Series({cid: held[f"{row.model}|{row.resolution}|{row.precision}"]["map50"]
                     for cid, row in first.iterrows()})
    table = BenchmarkTable(TABLE)
    configs, _ = split_by_coverage(enumerate_configs(load_space(), precisions=["fp32"]), table)
    seconds = re.search(r"^real\s+(\d+\.\d+)", (BENCH / "pi_repeat.log").read_text(), re.M)
    summary = {"hardware_seconds": float(seconds.group(1)),
               "median_abs_latency_change_pct": 100 * (repeat.latency_median_ms / first.latency_median_ms - 1).abs().median(),
               "max_memory_change_mb": (repeat.memory_mb - first.memory_mb).abs().max()}
    for label, cap in [("latency", None), ("joint", 140)]:
        run_comparisons(OUT / label, cap)
        masks = [f.latency_median_ms.le(500) & f.memory_mb.le(cap if cap else float("inf"))
                 for f in (first, repeat)]
        scorer = Scorer(configs, max_latency_ms=500, max_memory_mb=cap)
        algorithm = HeuristicBestFirstSearch(scorer, max_latency_ms=500, max_memory_mb=cap)
        times = []
        for _ in range(101):
            start = time.perf_counter()
            result = algorithm.run(Evaluator(table, budget=4), configs)
            times.append(1000 * (time.perf_counter() - start))
        cid = result.best_config_id
        summary[label] = {"n_feasible": int(masks[0].sum()), "changes": int((masks[0] != masks[1]).sum()),
                          "queries": result.evaluated, "selection": cid, "holdout_map50": acc[cid],
                          "holdout_regret": acc[masks[1]].max() - acc[cid],
                          "replay_median_ms": statistics.median(times[1:])}
    plot_measurements(first)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
