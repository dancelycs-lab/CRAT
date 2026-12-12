"""Discrete-time planar plant and state-constraint utilities."""
import numpy as np

def reference(time_value: float, phase: float) -> np.ndarray:
    return np.array(
        [
            0.88 * np.sin(0.68 * time_value + phase),
            0.86 * np.sin(0.94 * time_value + 0.7 * phase),
        ]
    )


def step_plant(state, control, parameters, disturbance, cfg):
    gx, gy, dx, dy, nonlinearity = parameters
    position = state[:2].copy()
    velocity = state[2:].copy()
    acceleration = np.array(
        [
            gx * control[0] - dx * velocity[0] + nonlinearity * position[0] ** 3,
            gy * control[1] - dy * velocity[1] + nonlinearity * position[1] ** 3,
        ]
    ) + disturbance
    next_state = state.copy()
    next_state[:2] = position + cfg.dt * velocity
    next_state[2:] = velocity + cfg.dt * acceleration
    return next_state


def safety_margin(state, cfg):
    return float(
        min(
            cfg.position_limit - np.max(np.abs(state[:2])),
            cfg.velocity_limit - np.max(np.abs(state[2:])),
        )
    )


