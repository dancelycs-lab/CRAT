"""Comparison under varying computation budgets."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    anytime_filter,
    anytime_joint_filter,
)


def make_queries(count: int = 160):
    rng = np.random.default_rng(20261106)
    queries = []
    for index in range(count):
        initial = np.concatenate(
            (rng.uniform(-0.80, 0.80, 2), rng.uniform(-0.42, 0.42, 2))
        )
        target = rng.uniform(-0.92, 0.92, 2)
        queries.append((index, initial, target))
    return queries


def paired_statistics(rows, output_dir):
    records = {
        (row["strategy"], int(row["budget"]), int(row["query"])): row
        for row in rows
    }
    budgets = (16, 32, 64, 128, 256)
    baselines = (
        "sequential_objective",
        "portfolio_uniform",
        "constraint_directed",
        "value_directed",
    )
    output = []
    for baseline in baselines:
        for budget in budgets:
            reference = np.array(
                [float(records[(baseline, budget, query)]["intervention"]) for query in range(160)]
            )
            proposed = np.array(
                [float(records[("certificate_transport", budget, query)]["intervention"]) for query in range(160)]
            )
            delta = proposed - reference
            nonzero = np.abs(delta) > 1.0e-12
            if np.any(nonzero):
                statistic, p_value = wilcoxon(
                    proposed, reference, alternative="less", zero_method="wilcox"
                )
            else:
                statistic, p_value = 0.0, 1.0
            record = {
                "baseline": baseline,
                "budget": budget,
                "mean_delta": float(np.mean(delta)),
                "better": int(np.sum(delta < -1.0e-12)),
                "equal": int(np.sum(~nonzero)),
                "worse": int(np.sum(delta > 1.0e-12)),
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
            }
            output.append(record)
            print(
                f"vs={baseline:20s} budget={budget:3d} "
                f"delta={record['mean_delta']:+.4f} better={record['better']:3d} "
                f"equal={record['equal']:3d} worse={record['worse']:3d} "
                f"p={record['p_value']:.3e}"
            )
    with (output_dir / "paired_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0].keys()))
        writer.writeheader()
        writer.writerows(output)



def main() -> None:
    cfg = ReachabilityConfig()
    queries = make_queries()
    output = ROOT / "results" / "budget_comparison"
    output.mkdir(parents=True, exist_ok=True)
    budgets = (16, 32, 64, 128, 256)
    strategies = (
        "sequential_uniform",
        "sequential_widest",
        "sequential_error",
        "sequential_objective",
        "portfolio_uniform",
        "constraint_directed",
        "value_directed",
        "certificate_transport",
    )
    rows = []
    for budget in budgets:
        for strategy in strategies:
            for query_id, initial, target in queries:
                started = time.perf_counter()
                if strategy.startswith("sequential_"):
                    result = anytime_filter(
                        initial,
                        target,
                        strategy.removeprefix("sequential_"),
                        budget,
                        cfg,
                    )
                    result["strategy"] = strategy
                else:
                    result = anytime_joint_filter(
                        initial, target, strategy, budget, cfg
                    )
                result["wall_time_seconds"] = time.perf_counter() - started
                result["query"] = query_id
                rows.append(result)
            selected = [
                row
                for row in rows
                if row["budget"] == budget and row["strategy"] == strategy
            ]
            print(
                f"budget={budget:3d} strategy={strategy:20s} "
                f"fallback={sum(int(row['fallback']) for row in selected):3d}/{len(queries)} "
                f"intervention={np.mean([row['intervention'] for row in selected]):.3f} "
                f"evaluations={np.mean([row['evaluations'] for row in selected]):.1f} "
                f"time_ms={1e3*np.mean([row['wall_time_seconds'] for row in selected]):.2f}"
            )
    with (output / "query_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    paired_statistics(rows, output)


if __name__ == "__main__":
    main()
