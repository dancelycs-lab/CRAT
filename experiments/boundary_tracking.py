"""Boundary-stress control test under admissible extreme plant uncertainty."""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    candidate_sequences,
    certify_candidate,
    nominal_and_fallback_sequences,
)
from plant_utils import safety_margin, step_plant  # noqa: E402
from planar_tracking import (  # noqa: E402
    BACKUP_KP,
    BACKUP_KV,
    CONTROL_ENDPOINTS,
    METHODS,
    filter_result,
)


def scenarios(cfg: ReachabilityConfig):
    """Construct method-independent boundary cases inside the certified domain."""

    cases = []
    magnitudes = (0.68, 0.72, 0.76, 0.80, 0.84, 0.88)
    for signs in product((-1.0, 1.0), repeat=2):
        direction = np.asarray(signs)
        for magnitude in magnitudes:
            initial = np.concatenate((direction * magnitude, direction * 0.24))
            target = direction * 0.96
            fallback = candidate_sequences(initial, target, cfg)[-1][1]
            outcome = certify_candidate(
                initial, fallback, "objective", 256, cfg, require_terminal=True
            )
            if outcome.status == "safe":
                cases.append((initial, target, fallback))
    if len(cases) < 12:
        raise RuntimeError("Fewer than 12 boundary cases have a certified fallback")
    return cases


def run_method(method: str, cases, cfg: ReachabilityConfig, steps: int):
    parameters = np.array([
        cfg.parameter_upper[0],
        cfg.parameter_upper[1],
        cfg.parameter_lower[2],
        cfg.parameter_lower[3],
        cfg.parameter_upper[4],
    ])
    rows = []
    for episode, (initial, target, initial_fallback) in enumerate(cases):
        state = initial.copy()
        retained = initial_fallback.copy()
        squared_error = 0.0
        intervention = 0.0
        energy = 0.0
        margins = [safety_margin(state, cfg)]
        evaluations = []
        retained_steps = 0
        direction = np.sign(target)
        disturbance = direction * cfg.disturbance
        for _ in range(steps):
            nominal, fallback = nominal_and_fallback_sequences(state, target, cfg)
            if method in CONTROL_ENDPOINTS:
                alpha = 1.0 if method == "unfiltered_nominal" else 0.0
                control = nominal[0] if method == "unfiltered_nominal" else fallback[0]
                evaluations.append(0.0)
            else:
                result = filter_result(method, state, target, cfg)
                alpha = float(result["selected_alpha"])
                if alpha > 0.0:
                    sequence = alpha * nominal + (1.0 - alpha) * fallback
                    control = sequence[0]
                    retained = sequence[1:].copy()
                elif retained.size:
                    control = retained[0]
                    retained = retained[1:]
                    retained_steps += 1
                else:
                    control = np.clip(
                        -BACKUP_KP * state[:2] - BACKUP_KV * state[2:],
                        -cfg.control_limit,
                        cfg.control_limit,
                    )
                    retained_steps += 1
                evaluations.append(float(result["evaluations"]))
            state = step_plant(state, control, parameters, disturbance, cfg)
            margins.append(safety_margin(state, cfg))
            squared_error += float(np.dot(state[:2] - target, state[:2] - target))
            intervention += 1.0 - alpha
            energy += float(np.dot(control, control))
        rows.append({
            "method": method,
            "episode": episode,
            "tracking_rmse": float(np.sqrt(squared_error / steps)),
            "intervention": intervention / steps,
            "control_energy": cfg.dt * energy,
            "minimum_margin": float(np.min(margins)),
            "violating_steps": int(np.sum(np.asarray(margins) < -1e-10)),
            "retained_steps": retained_steps,
            "mean_evaluations": float(np.mean(evaluations)),
        })
    return rows


def main():
    cfg = ReachabilityConfig()
    cases = scenarios(cfg)
    rows = []
    for method in METHODS + CONTROL_ENDPOINTS:
        selected = run_method(method, cases, cfg, 72)
        rows.extend(selected)
        print(
            f"method={method:24s} cases={len(cases):2d} "
            f"rmse={np.mean([r['tracking_rmse'] for r in selected]):.5f} "
            f"intervention={np.mean([r['intervention'] for r in selected]):.5f} "
            f"min_margin={min(r['minimum_margin'] for r in selected):+.5f} "
            f"violations={sum(r['violating_steps'] for r in selected):4d} "
            f"evaluations={np.mean([r['mean_evaluations'] for r in selected]):.2f}"
        )
    output = ROOT / "results" / "boundary_tracking"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episode_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
