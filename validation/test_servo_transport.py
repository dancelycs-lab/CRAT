"""Sampled soundness audit for transported four-axis servo controls."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from joint_servo_reachability import ServoConfig, filter_control, sequences  # noqa: E402


def simulate_margin(initial, controls, parameters, disturbances, cfg):
    n = cfg.axes
    state = np.asarray(initial).copy()
    margin = min(cfg.position_limit-np.max(np.abs(state[:n])), cfg.velocity_limit-np.max(np.abs(state[n:])))
    gains = parameters[:n]; damping = parameters[n:2*n]
    coupling, nonlinear = parameters[-2:]
    for control, disturbance in zip(controls, disturbances):
        q, velocity = state[:n].copy(), state[n:].copy()
        lap = np.empty(n)
        lap[0] = q[1]-q[0]; lap[-1] = q[-2]-q[-1]
        lap[1:-1] = q[:-2]-2*q[1:-1]+q[2:]
        acceleration = gains*control-damping*velocity+coupling*lap+nonlinear*q**3+disturbance
        state[:n] = q+cfg.dt*velocity
        state[n:] = velocity+cfg.dt*acceleration
        margin = min(margin, cfg.position_limit-np.max(np.abs(state[:n])), cfg.velocity_limit-np.max(np.abs(state[n:])))
    return float(margin)


def main():
    cfg = ServoConfig()
    query_rng = np.random.default_rng(20261110)
    sample_rng = np.random.default_rng(20261111)
    minimum = np.inf
    violations = 0
    count = 0
    for _ in range(120):
        initial = np.concatenate((query_rng.uniform(-0.62, 0.62, cfg.axes), query_rng.uniform(-0.28, 0.28, cfg.axes)))
        target = query_rng.uniform(-0.90, 0.90, cfg.axes)
        result = filter_control(initial, target, "transport", 32, cfg)
        alpha = result["selected_alpha"]
        nominal, fallback, _ = sequences(initial, target, cfg)
        controls = alpha*nominal+(1-alpha)*fallback
        for _ in range(100):
            sampled_initial = initial+sample_rng.uniform(-cfg.initial_radius, cfg.initial_radius, 2*cfg.axes)
            parameters = sample_rng.uniform(np.asarray(cfg.parameter_lower), np.asarray(cfg.parameter_upper))
            disturbances = sample_rng.uniform(-cfg.disturbance, cfg.disturbance, (cfg.horizon, cfg.axes))
            margin = simulate_margin(sampled_initial, controls, parameters, disturbances, cfg)
            minimum = min(minimum, margin); violations += int(margin < -1e-10); count += 1
    print(f"Servo transported-control samples: {count}")
    print(f"Observed safety violations: {violations}")
    print(f"Minimum sampled safety margin: {minimum:.6e}")
    if violations:
        raise AssertionError("Four-axis certificate transport produced sampled violations")
    print("Result: PASS")


if __name__ == "__main__":
    main()
