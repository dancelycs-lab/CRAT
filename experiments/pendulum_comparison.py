"""Static-query and closed-loop validation on an uncertain inverted pendulum."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pendulum_reachability import (  # noqa: E402
    PendulumConfig,
    fixed_precision_filter,
    joint_filter,
    nominal_and_backup,
    sequential_filter,
    simulate_step,
)


METHODS = (
    "asv_uniform",
    "ara_error",
    "cdra_constraint",
    "fagil_global_lipschitz",
    "fixed_precision_psf",
    "proposed_transport",
)


def apply_filter(method: str, state, target, cfg):
    if method == "asv_uniform":
        return sequential_filter(state, target, "uniform", 32, cfg)
    if method == "ara_error":
        return sequential_filter(state, target, "error", 32, cfg)
    if method == "cdra_constraint":
        return joint_filter(state, target, "constraint_directed", 32, cfg)
    if method == "fagil_global_lipschitz":
        return joint_filter(state, target, "global_lipschitz_transport", 32, cfg)
    if method == "fixed_precision_psf":
        return fixed_precision_filter(state, target, 64, cfg)
    return joint_filter(state, target, "certificate_transport", 32, cfg)


def static_queries(cfg: PendulumConfig, count: int, seed: int):
    rng = np.random.default_rng(seed)
    queries = [
        (rng.uniform([-0.58, -0.65], [0.58, 0.65]), float(rng.uniform(-0.55, 0.55)))
        for _ in range(count)
    ]
    rows = []
    for method in METHODS:
        for query, (state, target) in enumerate(queries):
            result = apply_filter(method, state, target, cfg)
            result.update({"method": method, "query": query})
            rows.append(result)
        selected = [row for row in rows if row["method"] == method]
        print(
            f"static method={method:20s} "
            f"intervention={np.mean([r['intervention'] for r in selected]):.5f} "
            f"fallback={sum(r['fallback'] for r in selected):3d}/{count} "
            f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f}"
        )
    return rows


def closed_loop(cfg: PendulumConfig, episodes: int, steps: int, seed: int):
    rng = np.random.default_rng(seed)
    scenarios = []
    for episode in range(episodes):
        initial = rng.uniform([-0.42, -0.30], [0.42, 0.30])
        parameters = rng.uniform(cfg.parameter_lower, cfg.parameter_upper)
        disturbances = rng.uniform(-cfg.disturbance, cfg.disturbance, steps)
        # A constant set-point is used because the nominal controller is a
        # set-point tracker, whereas the retained backup regulates the upright
        # equilibrium.  This makes intervention measure the intended
        # performance/safety conflict instead of prediction mismatch.
        reference = float(rng.uniform(-0.42, 0.42))
        references = np.full(steps, reference)
        scenarios.append((initial, parameters, disturbances, references))

    rows = []
    for method in METHODS:
        for episode, (initial, parameters, disturbances, references) in enumerate(scenarios):
            state = initial.copy()
            squared_error = 0.0
            intervention = 0.0
            energy = 0.0
            violations = 0
            minimum_margin = np.inf
            evaluations = 0
            for step in range(steps):
                target = float(references[step])
                result = apply_filter(method, state, target, cfg)
                nominal, backup = nominal_and_backup(state, target, cfg)
                alpha = result["selected_alpha"]
                control = float(alpha*nominal[0] + (1.0-alpha)*backup[0])
                state = simulate_step(state, control, parameters, disturbances[step], cfg)
                margin = min(cfg.angle_limit-abs(state[0]), cfg.velocity_limit-abs(state[1]))
                minimum_margin = min(minimum_margin, margin)
                violations += int(margin < 0.0)
                squared_error += (state[0]-target)**2
                intervention += 1.0-alpha
                energy += control**2
                evaluations += result["evaluations"]
            rows.append({
                "method": method,
                "episode": episode,
                "tracking_rmse": np.sqrt(squared_error/steps),
                "intervention": intervention/steps,
                "control_energy": energy/steps,
                "minimum_margin": minimum_margin,
                "violations": violations,
                "evaluations": evaluations/steps,
            })
        selected = [row for row in rows if row["method"] == method]
        print(
            f"closed method={method:20s} "
            f"rmse={np.mean([r['tracking_rmse'] for r in selected]):.5f} "
            f"intervention={np.mean([r['intervention'] for r in selected]):.5f} "
            f"energy={np.mean([r['control_energy'] for r in selected]):.5f} "
            f"violations={sum(r['violations'] for r in selected)} "
            f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f}"
        )
    return rows


def paired_report(rows):
    proposed = {r["episode"]: r for r in rows if r["method"] == "proposed_transport"}
    for baseline in METHODS[:-1]:
        comparison = {r["episode"]: r for r in rows if r["method"] == baseline}
        for metric in ("tracking_rmse", "intervention"):
            difference = np.array([
                proposed[i][metric]-comparison[i][metric] for i in sorted(proposed)
            ])
            nonzero = difference[np.abs(difference) > 1.0e-14]
            pvalue = 1.0 if nonzero.size == 0 else float(wilcoxon(nonzero).pvalue)
            print(
                f"paired baseline={baseline:20s} metric={metric:14s} "
                f"delta={difference.mean():+.6f} "
                f"better={np.sum(difference < -1e-12)}/{difference.size} p={pvalue:.3e}"
            )


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=240)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--steps", type=int, default=90)
    args = parser.parse_args()
    cfg = PendulumConfig()
    static = static_queries(cfg, args.queries, 20261120)
    dynamic = closed_loop(cfg, args.episodes, args.steps, 20261121)
    paired_report(dynamic)
    output = ROOT / "results" / "pendulum_comparison"
    write_csv(output / "static_queries.csv", static)
    write_csv(output / "closed_loop.csv", dynamic)


if __name__ == "__main__":
    main()
