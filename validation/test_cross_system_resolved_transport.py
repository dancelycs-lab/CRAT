"""Pointwise dominance of resolved transport over a global Lipschitz radius."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from joint_servo_reachability import ServoConfig, filter_control  # noqa: E402
from pendulum_reachability import PendulumConfig, joint_filter  # noqa: E402


def check_servo() -> tuple[int, int]:
    cfg = ServoConfig()
    rng = np.random.default_rng(20261126)
    strict = 0
    for _ in range(120):
        initial = np.concatenate((
            rng.uniform(-0.62, 0.62, cfg.axes),
            rng.uniform(-0.28, 0.28, cfg.axes),
        ))
        target = rng.uniform(-0.90, 0.90, cfg.axes)
        global_result = filter_control(initial, target, "global_transport", 32, cfg)
        resolved_result = filter_control(initial, target, "transport", 32, cfg)
        if resolved_result["selected_alpha"] + 1e-12 < global_result["selected_alpha"]:
            raise AssertionError("Resolved servo transport is smaller than global transport")
        if resolved_result["evaluations"] != global_result["evaluations"]:
            raise AssertionError("Servo propagation counts are not matched")
        strict += int(
            resolved_result["selected_alpha"]
            > global_result["selected_alpha"] + 1e-12
        )
    return 120, strict


def check_pendulum() -> tuple[int, int]:
    cfg = PendulumConfig()
    rng = np.random.default_rng(20261127)
    strict = 0
    for _ in range(240):
        initial = rng.uniform([-0.58, -0.65], [0.58, 0.65])
        target = float(rng.uniform(-0.55, 0.55))
        global_result = joint_filter(
            initial, target, "global_lipschitz_transport", 32, cfg
        )
        resolved_result = joint_filter(initial, target, "certificate_transport", 32, cfg)
        if resolved_result["selected_alpha"] + 1e-12 < global_result["selected_alpha"]:
            raise AssertionError("Resolved pendulum transport is smaller than global transport")
        if resolved_result["evaluations"] != global_result["evaluations"]:
            raise AssertionError("Pendulum propagation counts are not matched")
        strict += int(
            resolved_result["selected_alpha"]
            > global_result["selected_alpha"] + 1e-12
        )
    return 240, strict


def main() -> None:
    servo_total, servo_strict = check_servo()
    pendulum_total, pendulum_strict = check_pendulum()
    if servo_strict == 0 or pendulum_strict == 0:
        raise AssertionError("Resolved transport never strictly improves the global radius")
    print(
        f"servo_no_worse={servo_total}/{servo_total} "
        f"servo_strict={servo_strict}/{servo_total}"
    )
    print(
        f"pendulum_no_worse={pendulum_total}/{pendulum_total} "
        f"pendulum_strict={pendulum_strict}/{pendulum_total}"
    )
    print("Result: PASS")


if __name__ == "__main__":
    main()
