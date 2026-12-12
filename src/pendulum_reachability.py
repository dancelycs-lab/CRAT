"""Anytime reachability filters for an uncertain inverted-pendulum benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class PendulumConfig:
    dt: float = 0.04
    horizon: int = 20
    angle_limit: float = 0.75
    velocity_limit: float = 2.8
    # The actuator must dominate the worst gravitational torque at the safety
    # boundary; 12 N m gives 0.78*12 > 10.8*sin(0.75).
    control_limit: float = 12.0
    initial_radius: float = 0.002
    disturbance: float = 0.025
    # input gain, viscous damping, gravity/length coefficient
    parameter_lower: tuple[float, ...] = (0.78, 0.05, 8.8)
    parameter_upper: tuple[float, ...] = (1.22, 0.28, 10.8)


@dataclass(frozen=True)
class ParameterBox:
    lower: Array
    upper: Array
    depth: int = 0


@dataclass
class Evaluation:
    lower_margin: float
    witness_margin: float
    influence: Array
    global_influence: Array
    stage_margins: Array


@dataclass
class Certificate:
    alpha: float
    controls: Array
    leaves: list[tuple[ParameterBox, Evaluation]]
    evaluations: int = 1
    status: str = "unresolved"


def _product(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    values = (a * c, a * d, b * c, b * d)
    return float(min(values)), float(max(values))


def _sin_interval(lower: float, upper: float) -> tuple[float, float]:
    points = [lower, upper]
    first = int(np.ceil((lower - np.pi / 2.0) / np.pi))
    last = int(np.floor((upper - np.pi / 2.0) / np.pi))
    points.extend(np.pi / 2.0 + k * np.pi for k in range(first, last + 1))
    values = np.sin(points)
    return float(np.min(values)), float(np.max(values))


def exact_margin(initial: Array, controls: Array, parameters: Array, cfg: PendulumConfig) -> float:
    state = np.asarray(initial, dtype=float).copy()
    margin = min(cfg.angle_limit - abs(state[0]), cfg.velocity_limit - abs(state[1]))
    gain, damping, gravity = parameters
    for control in controls:
        theta, omega = state
        state = np.array(
            [
                theta + cfg.dt * omega,
                omega
                + cfg.dt
                * (gravity * np.sin(theta) - damping * omega + gain * control),
            ]
        )
        margin = min(
            margin,
            cfg.angle_limit - abs(state[0]),
            cfg.velocity_limit - abs(state[1]),
        )
    return float(margin)


def evaluate_box(initial: Array, controls: Array, box: ParameterBox, cfg: PendulumConfig) -> Evaluation:
    theta_lo, omega_lo = np.asarray(initial) - cfg.initial_radius
    theta_hi, omega_hi = np.asarray(initial) + cfg.initial_radius
    margin = min(
        cfg.angle_limit - max(abs(theta_lo), abs(theta_hi)),
        cfg.velocity_limit - max(abs(omega_lo), abs(omega_hi)),
    )
    influence = np.zeros(3)
    critical = 0
    stage_margins = [[
        cfg.angle_limit - max(abs(theta_lo), abs(theta_hi)),
        cfg.velocity_limit - max(abs(omega_lo), abs(omega_hi)),
    ]]
    for control in controls:
        next_theta_lo = theta_lo + cfg.dt * omega_lo
        next_theta_hi = theta_hi + cfg.dt * omega_hi
        gain_lo, gain_hi = _product(box.lower[0], box.upper[0], control, control)
        damping_lo, damping_hi = _product(
            box.lower[1], box.upper[1], omega_lo, omega_hi
        )
        sin_lo, sin_hi = _sin_interval(theta_lo, theta_hi)
        gravity_lo, gravity_hi = _product(
            box.lower[2], box.upper[2], sin_lo, sin_hi
        )
        next_omega_lo = omega_lo + cfg.dt * (
            gravity_lo - damping_hi + gain_lo - cfg.disturbance
        )
        next_omega_hi = omega_hi + cfg.dt * (
            gravity_hi - damping_lo + gain_hi + cfg.disturbance
        )
        theta_lo, theta_hi = next_theta_lo, next_theta_hi
        omega_lo, omega_hi = next_omega_lo, next_omega_hi
        local = np.array(
            [
                cfg.angle_limit - max(abs(theta_lo), abs(theta_hi)),
                cfg.velocity_limit - max(abs(omega_lo), abs(omega_hi)),
            ]
        )
        stage_margins.append(local.tolist())
        if np.min(local) < margin:
            margin = float(np.min(local))
            critical = int(np.argmin(local))
        influence[0] += cfg.dt * abs(control)
        influence[1] += cfg.dt * max(abs(omega_lo), abs(omega_hi))
        influence[2] += cfg.dt * max(abs(sin_lo), abs(sin_hi))
    center = 0.5 * (box.lower + box.upper)
    witness = exact_margin(initial, controls, center, cfg)
    global_influence = influence.copy()
    if critical == 0:
        # Position safety is affected through velocity, but the direct gravity
        # and damping effects are delayed; retaining all terms is conservative.
        influence *= np.array([1.0, 0.8, 0.8])
    return Evaluation(
        float(margin), witness, influence, global_influence,
        np.asarray(stage_margins, dtype=float),
    )


def nominal_and_backup(initial: Array, target: float, cfg: PendulumConfig) -> tuple[Array, Array]:
    nominal_state = np.asarray(initial, dtype=float).copy()
    backup_state = nominal_state.copy()
    nominal, backup = [], []
    for _ in range(cfg.horizon):
        un = float(np.clip(14.0 * (target - nominal_state[0]) - 4.0 * nominal_state[1], -cfg.control_limit, cfg.control_limit))
        ub = float(np.clip(-18.0 * backup_state[0] - 6.0 * backup_state[1], -cfg.control_limit, cfg.control_limit))
        nominal.append(un); backup.append(ub)
        nominal_state = np.array([
            nominal_state[0] + cfg.dt * nominal_state[1],
            nominal_state[1] + cfg.dt * (9.8*np.sin(nominal_state[0])-0.16*nominal_state[1]+un),
        ])
        backup_state = np.array([
            backup_state[0] + cfg.dt * backup_state[1],
            backup_state[1] + cfg.dt * (9.8*np.sin(backup_state[0])-0.16*backup_state[1]+ub),
        ])
    return np.asarray(nominal), np.asarray(backup)


def candidates(initial: Array, target: float, cfg: PendulumConfig):
    nominal, backup = nominal_and_backup(initial, target, cfg)
    return [
        (alpha, alpha * nominal + (1.0 - alpha) * backup)
        for alpha in (1.0, 0.82, 0.64, 0.46, 0.28, 0.0)
    ]


def transport_lipschitz(initial: Array, nominal: Array, backup: Array, cfg: PendulumConfig) -> float:
    theta_sensitivity = 0.0
    omega_sensitivity = 0.0
    bound = 0.0
    gain = cfg.parameter_upper[0]
    damping_factor = max(
        abs(1.0 - cfg.dt * cfg.parameter_lower[1]),
        abs(1.0 - cfg.dt * cfg.parameter_upper[1]),
    )
    gravity = cfg.parameter_upper[2]
    for un, ub in zip(nominal, backup):
        next_theta = theta_sensitivity + cfg.dt * omega_sensitivity
        next_omega = (
            gravity * cfg.dt * theta_sensitivity
            + damping_factor * omega_sensitivity
            + cfg.dt * gain * abs(un - ub)
        )
        theta_sensitivity, omega_sensitivity = next_theta, next_omega
        bound = max(bound, theta_sensitivity, omega_sensitivity)
    return max(bound, 1.0e-12)


def transport_sensitivities(nominal: Array, backup: Array, cfg: PendulumConfig) -> Array:
    """Return stage- and constraint-resolved blend sensitivities."""

    theta_sensitivity = 0.0
    omega_sensitivity = 0.0
    sensitivities = [[0.0, 0.0]]
    gain = cfg.parameter_upper[0]
    damping_factor = max(
        abs(1.0 - cfg.dt * cfg.parameter_lower[1]),
        abs(1.0 - cfg.dt * cfg.parameter_upper[1]),
    )
    gravity = cfg.parameter_upper[2]
    for un, ub in zip(nominal, backup):
        next_theta = theta_sensitivity + cfg.dt * omega_sensitivity
        next_omega = (
            gravity * cfg.dt * theta_sensitivity
            + damping_factor * omega_sensitivity
            + cfg.dt * gain * abs(un - ub)
        )
        theta_sensitivity, omega_sensitivity = next_theta, next_omega
        sensitivities.append([theta_sensitivity, omega_sensitivity])
    return np.asarray(sensitivities, dtype=float)


def transport_extension(certificate: Certificate, sensitivities: Array) -> float:
    """Largest coefficient increment certified by matched stage constraints."""

    stage_margins = np.min(
        np.stack([evaluation.stage_margins for _, evaluation in certificate.leaves]),
        axis=0,
    )
    mask = sensitivities > 1.0e-14
    if not np.any(mask):
        return 1.0 - certificate.alpha
    radius = float(np.min(stage_margins[mask] / sensitivities[mask]))
    return max(0.0, min(1.0 - certificate.alpha, radius))


def global_transport_extension(certificate: Certificate, lipschitz: float) -> float:
    """Global margin-to-radius rule used by the FAGIL-style baseline."""

    margin = min(evaluation.lower_margin for _, evaluation in certificate.leaves)
    radius = margin / max(lipschitz, 1.0e-12)
    return max(0.0, min(1.0 - certificate.alpha, radius))


def refresh(certificate: Certificate) -> None:
    if any(e.witness_margin < 0.0 for _, e in certificate.leaves):
        certificate.status = "unsafe"
    elif min(e.lower_margin for _, e in certificate.leaves) >= 0.0:
        certificate.status = "safe"
    else:
        certificate.status = "unresolved"


def initialize(alpha: float, initial: Array, controls: Array, cfg: PendulumConfig) -> Certificate:
    root = ParameterBox(np.asarray(cfg.parameter_lower), np.asarray(cfg.parameter_upper))
    certificate = Certificate(alpha, controls, [(root, evaluate_box(initial, controls, root, cfg))])
    refresh(certificate)
    return certificate


def split_dimension(box: ParameterBox, evaluation: Evaluation, strategy: str, root_width: Array) -> int:
    width = (box.upper - box.lower) / np.maximum(root_width, 1.0e-12)
    if strategy == "uniform":
        return int(box.depth % width.size)
    influence = evaluation.global_influence if strategy == "error" else evaluation.influence
    return int(np.argmax(width * np.maximum(influence, 1.0e-12)))


def refine(certificate: Certificate, initial: Array, strategy: str, cfg: PendulumConfig) -> int:
    if certificate.status != "unresolved":
        return 0
    root_width = np.asarray(cfg.parameter_upper) - np.asarray(cfg.parameter_lower)
    index = int(np.argmin([e.lower_margin for _, e in certificate.leaves]))
    box, evaluation = certificate.leaves.pop(index)
    dimension = split_dimension(box, evaluation, strategy, root_width)
    midpoint = 0.5 * (box.lower[dimension] + box.upper[dimension])
    lower_upper = box.upper.copy(); lower_upper[dimension] = midpoint
    upper_lower = box.lower.copy(); upper_lower[dimension] = midpoint
    for child in (
        ParameterBox(box.lower.copy(), lower_upper, box.depth + 1),
        ParameterBox(upper_lower, box.upper.copy(), box.depth + 1),
    ):
        certificate.leaves.append((child, evaluate_box(initial, certificate.controls, child, cfg)))
    certificate.evaluations += 2
    refresh(certificate)
    return 2


def features(certificate: Certificate, root_width: Array) -> tuple[float, float]:
    lower = min(e.lower_margin for _, e in certificate.leaves)
    witness = min(e.witness_margin for _, e in certificate.leaves)
    resolvability = max(witness, 0.0) / max(witness - lower, 1.0e-12)
    index = int(np.argmin([e.lower_margin for _, e in certificate.leaves]))
    box, evaluation = certificate.leaves[index]
    width = (box.upper - box.lower) / np.maximum(root_width, 1.0e-12)
    leverage = float(np.max(width * np.maximum(evaluation.influence, 1.0e-12)))
    return float(resolvability), leverage


def joint_filter(initial: Array, target: float, scheduler: str, budget: int, cfg: PendulumConfig) -> dict:
    nominal, backup = nominal_and_backup(initial, target, cfg)
    sensitivities = transport_sensitivities(nominal, backup, cfg)
    global_lipschitz = transport_lipschitz(initial, nominal, backup, cfg)
    certificates, used, best = [], 0, 0.0
    for alpha, controls in candidates(initial, target, cfg)[:-1]:
        if used >= budget:
            break
        certificate = initialize(alpha, initial, controls, cfg)
        certificates.append(certificate); used += 1
        if certificate.status == "safe":
            candidate = alpha
            if scheduler == "certificate_transport":
                candidate = alpha + transport_extension(certificate, sensitivities)
            elif scheduler == "global_lipschitz_transport":
                candidate = alpha + global_transport_extension(certificate, global_lipschitz)
            best = max(best, candidate)
    root_width = np.asarray(cfg.parameter_upper) - np.asarray(cfg.parameter_lower)
    while used + 2 <= budget:
        unresolved = [c for c in certificates if c.status == "unresolved" and c.alpha > best]
        if not unresolved:
            break
        scores = []
        for certificate in unresolved:
            resolvability, leverage = features(certificate, root_width)
            scores.append(resolvability * leverage)
        certificate = unresolved[int(np.argmax(scores))]
        used += refine(certificate, initial, "objective", cfg)
        if certificate.status == "safe":
            candidate = certificate.alpha
            if scheduler == "certificate_transport":
                candidate = certificate.alpha + transport_extension(certificate, sensitivities)
            elif scheduler == "global_lipschitz_transport":
                candidate = certificate.alpha + global_transport_extension(certificate, global_lipschitz)
            best = max(best, candidate)
    return {"selected_alpha": best, "intervention": 1.0-best, "fallback": int(best == 0.0), "evaluations": used}


def sequential_filter(initial: Array, target: float, strategy: str, budget: int, cfg: PendulumConfig) -> dict:
    used = 0
    for alpha, controls in candidates(initial, target, cfg)[:-1]:
        if used >= budget:
            break
        certificate = initialize(alpha, initial, controls, cfg)
        used += 1
        while certificate.status == "unresolved" and used + 2 <= budget:
            used += refine(certificate, initial, strategy, cfg)
        if certificate.status == "safe":
            return {"selected_alpha": alpha, "intervention": 1.0-alpha, "fallback": 0, "evaluations": used}
        if certificate.status == "unresolved":
            break
    return {"selected_alpha": 0.0, "intervention": 1.0, "fallback": 1, "evaluations": used}


def fixed_precision_filter(initial: Array, target: float, per_candidate_budget: int, cfg: PendulumConfig) -> dict:
    used = 0
    for alpha, controls in candidates(initial, target, cfg)[:-1]:
        certificate = initialize(alpha, initial, controls, cfg); local = 1; used += 1
        while certificate.status == "unresolved" and local + 2 <= per_candidate_budget:
            local += refine(certificate, initial, "uniform", cfg); used += 2
        if certificate.status == "safe":
            return {"selected_alpha": alpha, "intervention": 1.0-alpha, "fallback": 0, "evaluations": used}
    return {"selected_alpha": 0.0, "intervention": 1.0, "fallback": 1, "evaluations": used}


def simulate_step(state: Array, control: float, parameters: Array, disturbance: float, cfg: PendulumConfig) -> Array:
    gain, damping, gravity = parameters
    return np.array([
        state[0] + cfg.dt*state[1],
        state[1] + cfg.dt*(gravity*np.sin(state[0])-damping*state[1]+gain*control+disturbance),
    ])
