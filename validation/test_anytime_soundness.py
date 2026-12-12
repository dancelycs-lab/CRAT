"""Numerical containment tests for the interval reachability certificate."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anytime_reachability import (  # noqa: E402
    ParameterBox,
    ReachabilityConfig,
    candidate_sequences,
    evaluate_box,
)


def sampled_margin(initial, controls, parameters, disturbances, cfg):
    state = np.asarray(initial, dtype=float).copy()
    margin = min(
        cfg.position_limit - np.max(np.abs(state[:2])),
        cfg.velocity_limit - np.max(np.abs(state[2:])),
    )
    gx, gy, dx, dy, nonlinearity = parameters
    for control, disturbance in zip(controls, disturbances):
        position = state[:2].copy()
        velocity = state[2:].copy()
        acceleration = np.array(
            [
                gx * control[0] - dx * velocity[0] + nonlinearity * position[0] ** 3,
                gy * control[1] - dy * velocity[1] + nonlinearity * position[1] ** 3,
            ]
        ) + disturbance
        state[:2] = position + cfg.dt * velocity
        state[2:] = velocity + cfg.dt * acceleration
        margin = min(
            margin,
            cfg.position_limit - np.max(np.abs(state[:2])),
            cfg.velocity_limit - np.max(np.abs(state[2:])),
        )
    return float(margin)


def main() -> None:
    cfg = ReachabilityConfig()
    rng = np.random.default_rng(20261105)
    root = ParameterBox(
        np.asarray(cfg.parameter_lower, dtype=float),
        np.asarray(cfg.parameter_upper, dtype=float),
    )
    tested = 0
    smallest_slack = np.inf
    for _ in range(120):
        initial_center = np.concatenate(
            (rng.uniform(-0.82, 0.82, 2), rng.uniform(-0.45, 0.45, 2))
        )
        target = rng.uniform(-0.92, 0.92, 2)
        candidates = candidate_sequences(initial_center, target, cfg)
        alpha, controls = candidates[int(rng.integers(0, len(candidates)))]
        evaluation = evaluate_box(initial_center, controls, root, cfg)
        for _ in range(60):
            sampled_initial = initial_center + rng.uniform(
                -cfg.initial_radius, cfg.initial_radius, 4
            )
            parameters = rng.uniform(root.lower, root.upper)
            disturbances = rng.uniform(
                -cfg.disturbance, cfg.disturbance, (cfg.horizon, 2)
            )
            exact = sampled_margin(
                sampled_initial, controls, parameters, disturbances, cfg
            )
            slack = exact - evaluation.lower_margin
            if slack < -1.0e-10:
                raise AssertionError(
                    f"Interval containment failed: alpha={alpha}, slack={slack:.3e}"
                )
            smallest_slack = min(smallest_slack, slack)
            tested += 1
    print(f"Containment samples: {tested}")
    print(f"Minimum exact-minus-bound slack: {smallest_slack:.6e}")
    print("Result: PASS")


if __name__ == "__main__":
    main()
