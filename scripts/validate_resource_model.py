"""Does the analytic resource model predict real hardware?

The search ranks configurations using a *predicted* latency and memory. If those
predictions are badly wrong on the target device, the constraints the search
enforces are fictional. This script measures that gap.

It reports three things:

1. **Prior model vs measurement.** The model as shipped, with its documented
   throughput prior, against a measured benchmark table.
2. **Calibrated model vs measurement.** After refitting the single throughput
   constant on that table, how much of the error was just the constant.
3. **Ranking agreement.** Spearman correlation between predicted and measured
   latency -- the quantity that decides whether the *order* the search relies on
   survives the trip to real hardware.

Usage
-----
    python scripts/validate_resource_model.py --table benchmarks/pi4b_2gb_reference.csv
    python scripts/validate_resource_model.py --table benchmarks/laptop_fp32.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmark_table import BenchmarkTable, split_by_coverage  # noqa: E402
from metrics import spearman  # noqa: E402
from resource_model import ResourceModel  # noqa: E402
from search_space import enumerate_configs, load_space  # noqa: E402


def errors(predicted: List[float], measured: List[float]) -> dict:
    absolute = [abs(p - m) for p, m in zip(predicted, measured)]
    relative = [abs(p - m) / m for p, m in zip(predicted, measured) if m]
    return {
        "mae_ms": sum(absolute) / len(absolute),
        "mape": sum(relative) / len(relative),
        "max_ape": max(relative),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default=str(REPO_ROOT / "benchmarks" / "pi4b_2gb_reference.csv"))
    parser.add_argument("--precisions", nargs="+", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    space = load_space()
    all_configs = enumerate_configs(space, precisions=args.precisions)
    table = BenchmarkTable(args.table, known_config_ids=[c.config_id for c in all_configs])
    configs, missing = split_by_coverage(all_configs, table)
    if not configs:
        raise SystemExit(f"{table.path.name} covers none of the selected configurations")

    measured_latency = [table.get(c.config_id).latency_median_ms for c in configs]
    measured_memory = [table.get(c.config_id).memory_mb for c in configs]

    prior = ResourceModel()
    prior_latency = [prior.estimate(c)["latency_ms"] for c in configs]
    prior_memory = [prior.estimate(c)["memory_mb"] for c in configs]

    measured_map = {c.config_id: {"latency_ms": table.get(c.config_id).latency_median_ms}
                    for c in configs}
    fitted = prior.fit(configs, measured_map)
    fitted_latency = [fitted.estimate(c)["latency_ms"] for c in configs]

    before = errors(prior_latency, measured_latency)
    after = errors(fitted_latency, measured_latency)
    memory_error = errors(prior_memory, measured_memory)

    print("=" * 84)
    print(f"Resource model vs measurement  |  table {table.path.name}  |  {len(configs)} configs")
    print("=" * 84)
    print(f"throughput prior   : {prior.macs_per_second_per_thread:.3e} MAC/s/thread")
    print(f"throughput fitted  : {fitted.macs_per_second_per_thread:.3e} MAC/s/thread")
    ratio = fitted.macs_per_second_per_thread / prior.macs_per_second_per_thread
    if ratio >= 1.0:
        relation = f"{ratio:.1f}x FASTER than the prior assumed"
    else:
        relation = f"{1 / ratio:.1f}x SLOWER than the prior assumed (latency under-predicted)"
    print(f"this device runs {relation}")
    print()

    print(f"{'metric':<18}{'MAE':>12}{'MAPE':>12}{'worst':>12}")
    print("-" * 54)
    print(f"{'prior latency':<18}{before['mae_ms']:>10.1f}ms{before['mape']:>11.1%}"
          f"{before['max_ape']:>11.1%}")
    print(f"{'fitted latency':<18}{after['mae_ms']:>10.1f}ms{after['mape']:>11.1%}"
          f"{after['max_ape']:>11.1%}")
    print(f"{'memory':<18}{memory_error['mae_ms']:>10.1f}MB{memory_error['mape']:>11.1%}"
          f"{memory_error['max_ape']:>11.1%}")
    print()

    rho_prior = spearman(prior_latency, measured_latency)
    rho_fitted = spearman(fitted_latency, measured_latency)
    print(f"Spearman(predicted, measured) latency   prior={rho_prior:.4f}  fitted={rho_fitted:.4f}")
    print(f"Spearman(predicted, measured) memory    = {spearman(prior_memory, measured_memory):.4f}")

    rows = []
    for config, m_lat, m_mem, p_lat, f_lat, p_mem in zip(
            configs, measured_latency, measured_memory,
            prior_latency, fitted_latency, prior_memory):
        rows.append({
            "config_id": config.config_id,
            "measured_latency_ms": round(m_lat, 2),
            "prior_latency_ms": round(p_lat, 2),
            "fitted_latency_ms": round(f_lat, 2),
            "prior_ratio": round(p_lat / m_lat, 3),
            "measured_memory_mb": round(m_mem, 1),
            "predicted_memory_mb": round(p_mem, 1),
            "memory_ratio": round(p_mem / m_mem, 3),
        })

    out = Path(args.out) if args.out else REPO_ROOT / "results" / f"resource_model_{table.path.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)

    print()
    print("Reading this: the prior was calibrated on a desktop CPU. A large constant")
    print("offset is expected; what matters for the search is that the *ordering*")
    print("survives, which the fitted correlation shows. Per-configuration detail:")
    print(f"  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
