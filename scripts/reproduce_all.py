"""Rebuild every result in the final report with one command.

The report is generated from archived measurements, not from new runs, so
reproducing it needs no GPU, no detector and no Raspberry Pi -- only the four
packages in ``requirements-lock.txt``. The PDF is built by hand afterwards; this
script prints the recipe rather than running LaTeX.

This is a thin orchestrator. It deliberately does not re-implement any analysis:
it calls the same scripts the README documents, in the same order, and then
checks that the outputs the report cites actually appeared and still contain the
values the report quotes. A silent divergence is the failure mode worth catching.

Usage
-----
    python scripts/reproduce_all.py
    python scripts/reproduce_all.py --self-check     # also run the test suite
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"

#: Values the final report quotes. If the analysis drifts, one of these breaks.
EXPECTED = {
    "n_feasible_latency": 11,
    "n_feasible_joint": 8,
    "selection_latency": "yolov5s_r416_fp32_t4",
    "selection_joint": "yolov5s_r320_fp32_t4",
    "holdout_latency": 0.6065,
    "holdout_joint": 0.5419,
}

REQUIRED_OUTPUTS = [
    OUT / "deployment.pdf",
    OUT / "summary.json",
    OUT / "latency" / "multiseed.csv",
    OUT / "latency" / "proxies.csv",
    OUT / "joint" / "multiseed.csv",
    OUT / "joint" / "proxies.csv",
]


def run(label: str, command: list[str], cwd: Path) -> None:
    print(f"\n[{label}] {' '.join(command[1:])}", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(cwd))
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        print(f"  FAILED after {elapsed:.1f}s", file=sys.stderr)
        raise SystemExit(completed.returncode)
    print(f"  ok ({elapsed:.1f}s)")


def preflight() -> None:
    """Fail early and clearly instead of deep inside a plotting call."""
    print("Preflight")
    missing = []
    for module in ("numpy", "pandas", "matplotlib", "yaml"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        print(f"  ERROR: missing packages: {', '.join(missing)}", file=sys.stderr)
        print("         python -m pip install -r requirements-lock.txt", file=sys.stderr)
        raise SystemExit(2)

    table = ROOT / "benchmarks" / "pi4b_2gb_reference.csv"
    if not table.is_file():
        print(f"  ERROR: {table} not found", file=sys.stderr)
        raise SystemExit(2)
    print(f"  python  : {sys.version.split()[0]}")
    print(f"  table   : {table.name}")
    print("  packages: numpy pandas matplotlib pyyaml OK")


def verify() -> dict:
    """Check the artefacts exist and still contain the quoted numbers."""
    print("\nVerifying the outputs the report cites")
    missing = [p for p in REQUIRED_OUTPUTS if not p.is_file()]
    if missing:
        for path in missing:
            print(f"  MISSING: {path.relative_to(ROOT)}", file=sys.stderr)
        raise SystemExit(1)

    summary = json.loads((OUT / "summary.json").read_text())
    checks = [
        ("feasible configurations, latency cap", summary["latency"]["n_feasible"],
         EXPECTED["n_feasible_latency"]),
        ("feasible configurations, joint caps", summary["joint"]["n_feasible"],
         EXPECTED["n_feasible_joint"]),
        ("selection, latency cap", summary["latency"]["selection"],
         EXPECTED["selection_latency"]),
        ("selection, joint caps", summary["joint"]["selection"],
         EXPECTED["selection_joint"]),
        ("held-out mAP, latency cap", round(summary["latency"]["holdout_map50"], 4),
         EXPECTED["holdout_latency"]),
        ("held-out mAP, joint caps", round(summary["joint"]["holdout_map50"], 4),
         EXPECTED["holdout_joint"]),
    ]

    failed = 0
    for label, actual, expected in checks:
        ok = actual == expected
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {actual}")

    for path in REQUIRED_OUTPUTS:
        print(f"  present: {path.relative_to(ROOT)}")

    if failed:
        print(f"\n  {failed} value(s) differ from the report. Do not submit a PDF "
              f"built from this run.", file=sys.stderr)
        raise SystemExit(1)
    print("  all six headline values reproduced")
    return summary


def build_pdf() -> None:
    """Print the PDF recipe instead of running it.

    LaTeX is not part of the Python environment and may be missing or configured
    differently on the reader's machine, so the report is built by hand. The
    committed ``report/final_report.pdf`` is the reference output.
    """
    xelatex = shutil.which("xelatex")
    print("\nBuilding the PDF (manual step, not run by this script)")
    print("  The report needs XeLaTeX with Times New Roman installed.")
    if xelatex is None:
        print("  XeLaTeX was not found on PATH, so this step is not available here.")
        print("  The committed report/final_report.pdf can be read as is.")
    print("    cd report")
    print("    xelatex -halt-on-error final_report.tex")
    print("    xelatex -halt-on-error final_report.tex")
    print("  Two passes are needed for the references. Expected result: four A4 pages.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-check", action="store_true",
                        help="also run the numerical and evaluator self-checks")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("Reproducing the final report from the archived measurements")
    print("=" * 78)

    preflight()
    run("analysis", [sys.executable, str(ROOT / "scripts" / "final_experiment.py")], ROOT)
    summary = verify()

    if args.self_check:
        run("self-checks",
            [sys.executable, str(ROOT / "scripts" / "reproduce.py"),
             "--table", str(ROOT / "benchmarks" / "pi4b_2gb_reference.csv"),
             "--precisions", "fp32", "--max-latency", "500", "--quick"], ROOT)

    build_pdf()

    print("\n" + "=" * 78)
    print("Done. Where each result comes from:")
    print("=" * 78)
    print("  Figure 1            results/final/deployment.pdf")
    print("  Table 1 (random, greedy, ablations)")
    print("                      results/final/{latency,joint}/multiseed.csv")
    print("  Table 1 (NSC / MACs / parameters)")
    print("                      results/final/{latency,joint}/proxies.csv")
    print("  Table 2             results/final/summary.json")
    print("  Spearman values     results/final/{latency,joint}/proxy_rank_correlation.csv")
    print("  Hardware variation  benchmarks/pi_repeat.csv vs pi4b_2gb_reference.csv")
    print("  Held-out accuracy   benchmarks/holdout_accuracy.json")
    print(f"  Replay cost         {summary['latency']['replay_median_ms']:.3f} ms / search")
    return 0


if __name__ == "__main__":
    sys.exit(main())
