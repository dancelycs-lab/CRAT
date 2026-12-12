"""Comparison with reproducible adaptations of published method families."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    anytime_filter,
    anytime_joint_filter,
    fixed_precision_filter,
)


def main():
    cfg = ReachabilityConfig()
    rng = np.random.default_rng(20261112)
    queries = []
    for query in range(200):
        initial = np.concatenate((rng.uniform(-0.80, 0.80, 2), rng.uniform(-0.42, 0.42, 2)))
        target = rng.uniform(-0.92, 0.92, 2)
        queries.append((query, initial, target))
    methods = (
        "asv_uniform",
        "ara_error",
        "cdra_constraint",
        "fagil_global_lipschitz",
        "fixed_precision_psf",
        "proposed_transport",
    )
    rows = []
    for method in methods:
        for query, initial, target in queries:
            started = time.perf_counter()
            if method == "asv_uniform":
                result = anytime_filter(initial, target, "uniform", 32, cfg)
            elif method == "ara_error":
                result = anytime_filter(initial, target, "error", 32, cfg)
            elif method == "cdra_constraint":
                result = anytime_joint_filter(initial, target, "constraint_directed", 32, cfg)
            elif method == "fagil_global_lipschitz":
                result = anytime_joint_filter(initial, target, "global_transport", 32, cfg)
            elif method == "fixed_precision_psf":
                result = fixed_precision_filter(initial, target, 64, cfg)
            else:
                result = anytime_joint_filter(initial, target, "certificate_transport", 32, cfg)
            result.update({"method": method, "query": query, "time_ms": 1e3*(time.perf_counter()-started)})
            rows.append(result)
        selected = [row for row in rows if row["method"] == method]
        print(
            f"method={method:20s} fallback={sum(r['fallback'] for r in selected):3d}/200 "
            f"intervention={np.mean([r['intervention'] for r in selected]):.4f} "
            f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f} "
            f"time_ms={np.mean([r['time_ms'] for r in selected]):.2f}"
        )
    output = ROOT/"results"/"path_certification"
    output.mkdir(parents=True, exist_ok=True)
    with (output/"query_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
