"""Matched-budget certification on a coupled four-axis servo."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from joint_servo_reachability import ServoConfig, filter_control  # noqa: E402


def main():
    cfg = ServoConfig()
    rng = np.random.default_rng(20261110)
    queries = []
    for query in range(120):
        initial = np.concatenate((rng.uniform(-0.62, 0.62, cfg.axes), rng.uniform(-0.28, 0.28, cfg.axes)))
        target = rng.uniform(-0.90, 0.90, cfg.axes)
        queries.append((query, initial, target))
    strategies = ("uniform", "error", "constraint", "global_transport", "transport")
    budgets = (32, 64, 128)
    rows = []
    for budget in budgets:
        for strategy in strategies:
            for query, initial, target in queries:
                started = time.perf_counter()
                result = filter_control(initial, target, strategy, budget, cfg)
                result.update({"budget": budget, "query": query, "time_ms": 1e3*(time.perf_counter()-started)})
                rows.append(result)
            selected = [r for r in rows if r["budget"] == budget and r["strategy"] == strategy]
            print(
                f"budget={budget:3d} strategy={strategy:10s} "
                f"fallback={sum(r['fallback'] for r in selected):3d}/120 "
                f"intervention={np.mean([r['intervention'] for r in selected]):.4f} "
                f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f} "
                f"time_ms={np.mean([r['time_ms'] for r in selected]):.2f}"
            )
    output = ROOT/"results"/"servo_certification"
    output.mkdir(parents=True, exist_ok=True)
    with (output/"query_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
