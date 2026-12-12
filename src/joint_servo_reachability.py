"""Reachability analysis for a coupled four-axis mechanical servo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class ServoConfig:
    axes: int = 4
    dt: float = 0.055
    horizon: int = 14
    position_limit: float = 1.0
    velocity_limit: float = 1.70
    control_limit: float = 2.4
    initial_radius: float = 0.003
    disturbance: float = 0.010
    parameter_lower: tuple[float, ...] = (
        0.72, 0.76, 0.80, 0.74,
        0.08, 0.09, 0.10, 0.08,
        0.03, 0.10,
    )
    parameter_upper: tuple[float, ...] = (
        1.28, 1.24, 1.20, 1.26,
        0.38, 0.36, 0.34, 0.39,
        0.20, 0.40,
    )


@dataclass(frozen=True)
class Box:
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
    leaves: list[tuple[Box, Evaluation]]
    status: str = "unresolved"


def _product(a_lo, a_hi, b_lo, b_hi):
    values = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
    return float(min(values)), float(max(values))


def _laplacian_interval(q_lo, q_hi, axis):
    n = q_lo.size
    if axis == 0:
        return q_lo[1] - q_hi[0], q_hi[1] - q_lo[0]
    if axis == n - 1:
        return q_lo[n - 2] - q_hi[n - 1], q_hi[n - 2] - q_lo[n - 1]
    return (
        q_lo[axis - 1] - 2.0 * q_hi[axis] + q_lo[axis + 1],
        q_hi[axis - 1] - 2.0 * q_lo[axis] + q_hi[axis + 1],
    )


def _exact_margin(initial, controls, parameters, cfg):
    n = cfg.axes
    state = np.asarray(initial, dtype=float).copy()
    margin = min(
        cfg.position_limit - np.max(np.abs(state[:n])),
        cfg.velocity_limit - np.max(np.abs(state[n:])),
    )
    gains = parameters[:n]
    damping = parameters[n:2*n]
    coupling, nonlinear = parameters[-2:]
    for control in controls:
        q, velocity = state[:n].copy(), state[n:].copy()
        lap = np.empty(n)
        lap[0] = q[1] - q[0]
        lap[-1] = q[-2] - q[-1]
        lap[1:-1] = q[:-2] - 2.0 * q[1:-1] + q[2:]
        acceleration = gains * control - damping * velocity + coupling * lap + nonlinear * q**3
        state[:n] = q + cfg.dt * velocity
        state[n:] = velocity + cfg.dt * acceleration
        margin = min(
            margin,
            cfg.position_limit - np.max(np.abs(state[:n])),
            cfg.velocity_limit - np.max(np.abs(state[n:])),
        )
    return float(margin)


def evaluate(initial, controls, box, cfg):
    n = cfg.axes
    q_lo = np.asarray(initial[:n]) - cfg.initial_radius
    q_hi = np.asarray(initial[:n]) + cfg.initial_radius
    v_lo = np.asarray(initial[n:]) - cfg.initial_radius
    v_hi = np.asarray(initial[n:]) + cfg.initial_radius
    margin = min(
        cfg.position_limit - np.max(np.maximum(np.abs(q_lo), np.abs(q_hi))),
        cfg.velocity_limit - np.max(np.maximum(np.abs(v_lo), np.abs(v_hi))),
    )
    critical_axis = 0
    influence = np.zeros(2*n + 2)
    stage_margins = [np.concatenate((
        cfg.position_limit - np.maximum(np.abs(q_lo), np.abs(q_hi)),
        cfg.velocity_limit - np.maximum(np.abs(v_lo), np.abs(v_hi)),
    ))]
    for control in controls:
        next_q_lo = q_lo + cfg.dt * v_lo
        next_q_hi = q_hi + cfg.dt * v_hi
        next_v_lo = np.zeros(n)
        next_v_hi = np.zeros(n)
        for axis in range(n):
            if control[axis] >= 0.0:
                gain_lo = box.lower[axis] * control[axis]
                gain_hi = box.upper[axis] * control[axis]
            else:
                gain_lo = box.upper[axis] * control[axis]
                gain_hi = box.lower[axis] * control[axis]
            drag_lo, drag_hi = _product(
                box.lower[n + axis], box.upper[n + axis], v_lo[axis], v_hi[axis]
            )
            lap_lo, lap_hi = _laplacian_interval(q_lo, q_hi, axis)
            coupling_lo, coupling_hi = _product(
                box.lower[2*n], box.upper[2*n], lap_lo, lap_hi
            )
            nonlinear_lo, nonlinear_hi = _product(
                box.lower[2*n + 1], box.upper[2*n + 1], q_lo[axis]**3, q_hi[axis]**3
            )
            acceleration_lo = gain_lo - drag_hi + coupling_lo + nonlinear_lo - cfg.disturbance
            acceleration_hi = gain_hi - drag_lo + coupling_hi + nonlinear_hi + cfg.disturbance
            next_v_lo[axis] = v_lo[axis] + cfg.dt * acceleration_lo
            next_v_hi[axis] = v_hi[axis] + cfg.dt * acceleration_hi
            influence[axis] += cfg.dt * abs(control[axis])
            influence[n + axis] += cfg.dt * max(abs(v_lo[axis]), abs(v_hi[axis]))
            influence[2*n] += cfg.dt * max(abs(lap_lo), abs(lap_hi))
            influence[2*n + 1] += cfg.dt * max(abs(q_lo[axis]), abs(q_hi[axis]))**3
        q_lo, q_hi, v_lo, v_hi = next_q_lo, next_q_hi, next_v_lo, next_v_hi
        margins = np.concatenate(
            (
                cfg.position_limit - np.maximum(np.abs(q_lo), np.abs(q_hi)),
                cfg.velocity_limit - np.maximum(np.abs(v_lo), np.abs(v_hi)),
            )
        )
        stage_margins.append(margins.copy())
        index = int(np.argmin(margins))
        if margins[index] < margin:
            margin = float(margins[index])
            critical_axis = index % n
    global_influence = influence.copy()
    active = np.zeros_like(influence)
    active[critical_axis] = influence[critical_axis]
    active[n + critical_axis] = influence[n + critical_axis]
    active[2*n:] = influence[2*n:]
    witness = _exact_margin(initial, controls, 0.5 * (box.lower + box.upper), cfg)
    return Evaluation(
        float(margin), witness, active, global_influence,
        np.asarray(stage_margins, dtype=float),
    )


def sequences(initial, target, cfg):
    n = cfg.axes
    nominal_state = np.asarray(initial, dtype=float).copy()
    safe_state = nominal_state.copy()
    nominal, fallback = [], []
    for _ in range(cfg.horizon):
        u_nominal = np.clip(
            7.5 * (target - nominal_state[:n]) - 4.2 * nominal_state[n:],
            -cfg.control_limit, cfg.control_limit,
        )
        u_safe = np.clip(
            -6.8 * safe_state[:n] - 4.8 * safe_state[n:],
            -cfg.control_limit, cfg.control_limit,
        )
        nominal.append(u_nominal)
        fallback.append(u_safe)
        for state, control in ((nominal_state, u_nominal), (safe_state, u_safe)):
            q, velocity = state[:n].copy(), state[n:].copy()
            lap = np.empty(n)
            lap[0] = q[1] - q[0]
            lap[-1] = q[-2] - q[-1]
            lap[1:-1] = q[:-2] - 2.0*q[1:-1] + q[2:]
            acceleration = control - 0.22*velocity + 0.10*lap + 0.22*q**3
            state[:n] = q + cfg.dt*velocity
            state[n:] = velocity + cfg.dt*acceleration
    nominal, fallback = np.asarray(nominal), np.asarray(fallback)
    blend = (1.0, 0.82, 0.64, 0.46, 0.28, 0.0)
    return nominal, fallback, [(a, a*nominal + (1-a)*fallback) for a in blend]


def _status(certificate):
    if any(e.witness_margin < 0.0 for _, e in certificate.leaves):
        certificate.status = "unsafe"
    elif min(e.lower_margin for _, e in certificate.leaves) >= 0.0:
        certificate.status = "safe"
    else:
        certificate.status = "unresolved"


def initialize(alpha, initial, controls, cfg):
    box = Box(np.asarray(cfg.parameter_lower), np.asarray(cfg.parameter_upper))
    certificate = Certificate(alpha, controls, [(box, evaluate(initial, controls, box, cfg))])
    _status(certificate)
    return certificate


def _dimension(box, evaluation, strategy, root_width):
    width = (box.upper-box.lower)/np.maximum(root_width, 1e-12)
    if strategy == "uniform":
        candidates = np.flatnonzero(width > 1e-6)
        return int(candidates[box.depth % candidates.size])
    signal = evaluation.global_influence if strategy == "error" else evaluation.influence
    score = width*np.maximum(signal, 1e-12)
    score[width <= 1e-6] = -np.inf
    return int(np.argmax(score))


def refine(certificate, initial, strategy, cfg):
    index = int(np.argmin([e.lower_margin for _, e in certificate.leaves]))
    box, evaluation = certificate.leaves.pop(index)
    root_width = np.asarray(cfg.parameter_upper)-np.asarray(cfg.parameter_lower)
    dim = _dimension(box, evaluation, strategy, root_width)
    midpoint = 0.5*(box.lower[dim]+box.upper[dim])
    upper1, lower2 = box.upper.copy(), box.lower.copy()
    upper1[dim], lower2[dim] = midpoint, midpoint
    children = (Box(box.lower.copy(), upper1, box.depth+1), Box(lower2, box.upper.copy(), box.depth+1))
    for child in children:
        certificate.leaves.append((child, evaluate(initial, certificate.controls, child, cfg)))
    _status(certificate)


def _transport_lipschitz(initial, nominal, fallback, cfg):
    return float(np.max(_transport_sensitivities(initial, nominal, fallback, cfg)))


def _transport_sensitivities(initial, nominal, fallback, cfg):
    n = cfg.axes
    parameter_lo = np.asarray(cfg.parameter_lower)
    parameter_hi = np.asarray(cfg.parameter_upper)
    q_lo = np.asarray(initial[:n])-cfg.initial_radius
    q_hi = np.asarray(initial[:n])+cfg.initial_radius
    v_lo = np.asarray(initial[n:])-cfg.initial_radius
    v_hi = np.asarray(initial[n:])+cfg.initial_radius
    position_bound = float(np.max(np.maximum(np.abs(q_lo), np.abs(q_hi))))
    for u_nominal, u_fallback in zip(nominal, fallback):
        control_lo = np.minimum(u_nominal, u_fallback)
        control_hi = np.maximum(u_nominal, u_fallback)
        next_q_lo = q_lo + cfg.dt*v_lo
        next_q_hi = q_hi + cfg.dt*v_hi
        next_v_lo = np.zeros(n)
        next_v_hi = np.zeros(n)
        for axis in range(n):
            gain_values = (
                parameter_lo[axis]*control_lo[axis],
                parameter_lo[axis]*control_hi[axis],
                parameter_hi[axis]*control_lo[axis],
                parameter_hi[axis]*control_hi[axis],
            )
            drag_lo, drag_hi = _product(
                parameter_lo[n+axis], parameter_hi[n+axis], v_lo[axis], v_hi[axis]
            )
            lap_lo, lap_hi = _laplacian_interval(q_lo, q_hi, axis)
            coupling_lo, coupling_hi = _product(
                parameter_lo[2*n], parameter_hi[2*n], lap_lo, lap_hi
            )
            nonlinear_lo, nonlinear_hi = _product(
                parameter_lo[2*n+1], parameter_hi[2*n+1], q_lo[axis]**3, q_hi[axis]**3
            )
            acceleration_lo = min(gain_values)-drag_hi+coupling_lo+nonlinear_lo-cfg.disturbance
            acceleration_hi = max(gain_values)-drag_lo+coupling_hi+nonlinear_hi+cfg.disturbance
            next_v_lo[axis] = v_lo[axis]+cfg.dt*acceleration_lo
            next_v_hi[axis] = v_hi[axis]+cfg.dt*acceleration_hi
        q_lo, q_hi, v_lo, v_hi = next_q_lo, next_q_hi, next_v_lo, next_v_hi
        position_bound = max(
            position_bound,
            float(np.max(np.maximum(np.abs(q_lo), np.abs(q_hi)))),
        )
    sq = 0.0
    sv = 0.0
    sensitivities = [np.zeros(2*n)]
    gain = max(cfg.parameter_upper[:n])
    damping = max(cfg.parameter_upper[n:2*n])
    coupling = cfg.parameter_upper[2*n]
    nonlinear = cfg.parameter_upper[2*n+1]
    for u_nominal, u_fallback in zip(nominal, fallback):
        du = float(np.max(np.abs(u_nominal-u_fallback)))
        next_sq = sq + cfg.dt*sv
        next_sv = sv + cfg.dt*(gain*du + damping*sv + 4.0*coupling*sq + 3.0*nonlinear*position_bound**2*sq)
        sq, sv = next_sq, next_sv
        sensitivities.append(np.concatenate((np.full(n, sq), np.full(n, sv))))
    return np.asarray(sensitivities, dtype=float)


def _transport_extension(certificate, sensitivities):
    margins = np.min(
        np.stack([evaluation.stage_margins for _, evaluation in certificate.leaves]),
        axis=0,
    )
    mask = sensitivities > 1e-14
    if not np.any(mask):
        return 1.0-certificate.alpha
    radius = float(np.min(margins[mask]/sensitivities[mask]))
    return max(0.0, min(1.0-certificate.alpha, radius))


def _global_transport_extension(certificate, lipschitz):
    """Global margin-to-radius rule used by the FAGIL-style baseline."""

    margin = min(evaluation.lower_margin for _, evaluation in certificate.leaves)
    radius = margin / max(lipschitz, 1e-12)
    return max(0.0, min(1.0-certificate.alpha, radius))


def filter_control(initial, target, strategy, budget, cfg):
    nominal, fallback, candidates = sequences(initial, target, cfg)
    if strategy == 'fixed_precision':
        used = 0
        for alpha, controls in candidates[:-1]:
            certificate = initialize(alpha, initial, controls, cfg)
            local = 1
            while certificate.status == 'unresolved' and local + 2 <= 64:
                refine(certificate, initial, 'objective', cfg)
                local += 2
            used += local
            if certificate.status == 'safe':
                return dict(strategy=strategy, selected_alpha=alpha, intervention=1-alpha,
                            fallback=0, evaluations=used)
        return dict(strategy=strategy, selected_alpha=0., intervention=1., fallback=1, evaluations=used)
    certificates = []
    used = 0
    best = 0.0
    sensitivities = (_transport_sensitivities(initial, nominal, fallback, cfg)
                    if strategy in ('transport', 'global_transport') else None)
    global_lipschitz = float(np.max(sensitivities)) if sensitivities is not None else None
    for alpha, controls in candidates[:-1]:
        if used >= budget:
            break
        certificate = initialize(alpha, initial, controls, cfg)
        certificates.append(certificate)
        used += 1
        if certificate.status == "safe":
            extension = alpha
            if strategy == "transport":
                extension = min(1.0, alpha + _transport_extension(certificate, sensitivities))
            elif strategy == "global_transport":
                extension = min(1.0, alpha + _global_transport_extension(certificate, global_lipschitz))
            best = max(best, extension)
    while used+2 <= budget:
        unresolved = [c for c in certificates if c.status == "unresolved" and c.alpha > best]
        if not unresolved:
            break
        if strategy == "uniform":
            certificate = unresolved[used % len(unresolved)]
            dimension_strategy = "uniform"
        else:
            scores = []
            for certificate in unresolved:
                lower = min(e.lower_margin for _, e in certificate.leaves)
                witness = min(e.witness_margin for _, e in certificate.leaves)
                gap = max(witness-lower, 1e-12)
                scores.append(max(witness, 0.0)/gap)
            certificate = unresolved[int(np.argmax(scores))]
            dimension_strategy = "error" if strategy == "error" else "objective"
        refine(certificate, initial, dimension_strategy, cfg)
        used += 2
        if certificate.status == "safe":
            extension = certificate.alpha
            if strategy == "transport":
                extension = min(1.0, certificate.alpha + _transport_extension(certificate, sensitivities))
            elif strategy == "global_transport":
                extension = min(1.0, certificate.alpha + _global_transport_extension(certificate, global_lipschitz))
            best = max(best, extension)
    return {"strategy": strategy, "selected_alpha": best, "intervention": 1-best, "fallback": int(best == 0.0), "evaluations": used}
