"""Distribution-shift audit without retuning the anytime filter."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    anytime_filter,
    anytime_joint_filter,
    candidate_sequences,
    certify_candidate,
)


def configurations():
    base = ReachabilityConfig()
    return {
        "nominal": base,
        "wide_gain": replace(
            base,
            parameter_lower=(0.55, 0.62, 0.08, 0.10, 0.12),
            parameter_upper=(1.42, 1.36, 0.40, 0.35, 0.42),
        ),
        "wide_drag": replace(
            base,
            parameter_lower=(0.72, 0.80, 0.04, 0.05, 0.12),
            parameter_upper=(1.25, 1.18, 0.62, 0.58, 0.42),
        ),
        "strong_nonlinearity": replace(
            base,
            parameter_lower=(0.72, 0.80, 0.08, 0.10, 0.05),
            parameter_upper=(1.25, 1.18, 0.40, 0.35, 0.68),
        ),
        "tight_constraints": replace(
            base, position_limit=0.90, velocity_limit=1.35
        ),
        "long_horizon": replace(base, dt=0.07, horizon=16),
    }


def eligible_queries(cfg, seed, count=120):
    rng = np.random.default_rng(seed)
    queries = []
    attempts = 0
    while len(queries) < count and attempts < 5000:
        attempts += 1
        initial = np.concatenate(
            (rng.uniform(-0.72, 0.72, 2), rng.uniform(-0.34, 0.34, 2))
        )
        target = rng.uniform(-0.88, 0.88, 2)
        fallback = candidate_sequences(initial, target, cfg)[-1][1]
        outcome = certify_candidate(initial, fallback, "objective", 1, cfg)
        if outcome.status == "safe":
            queries.append((len(queries), initial, target))
    if len(queries) < count:
        raise RuntimeError(f"Only {len(queries)} fallback-certified queries found")
    return queries, attempts


def main() -> None:
    output = ROOT / "results" / "uncertainty_comparison"
    output.mkdir(parents=True, exist_ok=True)
    strategies = (
        "sequential_objective",
        "constraint_directed",
        "certificate_transport",
    )
    rows = []
    for config_id, (name, cfg) in enumerate(configurations().items()):
        queries, attempts = eligible_queries(cfg, 20261200 + config_id)
        print(f"scenario={name:20s} eligible=120/{attempts}")
        for strategy in strategies:
            for query_id, initial, target in queries:
                if strategy == "sequential_objective":
                    result = anytime_filter(initial, target, "objective", 32, cfg)
                    result["strategy"] = strategy
                else:
                    result = anytime_joint_filter(
                        initial, target, strategy, 32, cfg
                    )
                result.update({"scenario": name, "query": query_id})
                rows.append(result)
            selected = [
                row
                for row in rows
                if row["scenario"] == name and row["strategy"] == strategy
            ]
            print(
                f"  {strategy:22s} fallback={sum(int(r['fallback']) for r in selected):3d} "
                f"intervention={np.mean([r['intervention'] for r in selected]):.4f} "
                f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f}"
            )
    with (output / "query_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
