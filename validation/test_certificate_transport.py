"""Stress-test controls obtained by sound certificate transport."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    anytime_joint_filter,
    nominal_and_fallback_sequences,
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
    query_rng = np.random.default_rng(20261106)
    sample_rng = np.random.default_rng(20261107)
    tested = 0
    violations = 0
    minimum_margin = np.inf
    for _ in range(160):
        initial = np.concatenate(
            (query_rng.uniform(-0.80, 0.80, 2), query_rng.uniform(-0.42, 0.42, 2))
        )
        target = query_rng.uniform(-0.92, 0.92, 2)
        result = anytime_joint_filter(
            initial, target, "certificate_transport", 32, cfg
        )
        alpha = float(result["selected_alpha"])
        nominal, fallback = nominal_and_fallback_sequences(initial, target, cfg)
        controls = alpha * nominal + (1.0 - alpha) * fallback
        for _ in range(100):
            sampled_initial = initial + sample_rng.uniform(
                -cfg.initial_radius, cfg.initial_radius, 4
            )
            parameters = sample_rng.uniform(
                np.asarray(cfg.parameter_lower), np.asarray(cfg.parameter_upper)
            )
            disturbances = sample_rng.uniform(
                -cfg.disturbance, cfg.disturbance, (cfg.horizon, 2)
            )
            margin = sampled_margin(
                sampled_initial, controls, parameters, disturbances, cfg
            )
            minimum_margin = min(minimum_margin, margin)
            violations += int(margin < -1.0e-10)
            tested += 1
    print(f"Transported-control samples: {tested}")
    print(f"Observed safety violations: {violations}")
    print(f"Minimum sampled safety margin: {minimum_margin:.6e}")
    if violations:
        raise AssertionError("Certificate transport produced sampled violations")
    print("Result: PASS")


if __name__ == "__main__":
    main()
