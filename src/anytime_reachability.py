"""Sound interval reachability and anytime candidate certification."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


Array = np.ndarray

BACKUP_P = np.array([[1.77951994, 0.48999873], [0.48999873, 0.69687264]])
BACKUP_RADIUS = 1.115251906685


@dataclass(frozen=True)
class ReachabilityConfig:
    dt: float = 0.08
    horizon: int = 12
    position_limit: float = 1.0
    velocity_limit: float = 1.55
    control_limit: float = 2.2
    initial_radius: float = 0.004
    disturbance: float = 0.012
    parameter_lower: tuple[float, ...] = (0.72, 0.80, 0.08, 0.10, 0.12)
    parameter_upper: tuple[float, ...] = (1.25, 1.18, 0.40, 0.35, 0.42)


@dataclass(frozen=True)
class ParameterBox:
    lower: Array
    upper: Array
    depth: int = 0


@dataclass
class BoundEvaluation:
    lower_margin: float
    witness_margin: float
    critical_axis: int
    influence: Array
    global_influence: Array
    stage_margins: Array
    terminal_axis_margins: Array
    terminal_witness_margin: float
    final_abs_bounds: Array


@dataclass
class CandidateOutcome:
    status: str
    evaluations: int
    lower_margin: float


@dataclass
class IncrementalCertificate:
    alpha: float
    controls: Array
    leaves: list[tuple[ParameterBox, BoundEvaluation]]
    evaluations: int = 1
    status: str = "unresolved"
    require_terminal: bool = False


def _interval_product(a_lo: Array, a_hi: Array, b_lo: Array, b_hi: Array) -> tuple[Array, Array]:
    products = np.stack((a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi))
    return np.min(products, axis=0), np.max(products, axis=0)


def _scalar_interval_product(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> tuple[float, float]:
    values = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
    return float(min(values)), float(max(values))


def _gain_times_control(gain_lo: float, gain_hi: float, control: float) -> tuple[float, float]:
    if control >= 0.0:
        return gain_lo * control, gain_hi * control
    return gain_hi * control, gain_lo * control


def _exact_margin(initial: Array, controls: Array, parameters: Array, cfg: ReachabilityConfig) -> float:
    state = np.asarray(initial, dtype=float).copy()
    margin = min(
        cfg.position_limit - np.max(np.abs(state[:2])),
        cfg.velocity_limit - np.max(np.abs(state[2:])),
    )
    gx, gy, dx, dy, nonlinearity = parameters
    for control in controls:
        position = state[:2]
        velocity = state[2:]
        acceleration = np.array(
            [
                gx * control[0] - dx * velocity[0] + nonlinearity * position[0] ** 3,
                gy * control[1] - dy * velocity[1] + nonlinearity * position[1] ** 3,
            ]
        )
        state[:2] = position + cfg.dt * velocity
        state[2:] = velocity + cfg.dt * acceleration
        margin = min(
            margin,
            cfg.position_limit - np.max(np.abs(state[:2])),
            cfg.velocity_limit - np.max(np.abs(state[2:])),
        )
    return float(margin)


def _exact_terminal_capture_margin(
    initial: Array, controls: Array, parameters: Array, cfg: ReachabilityConfig
) -> float:
    state = np.asarray(initial, dtype=float).copy()
    gx, gy, dx, dy, nonlinearity = parameters
    for control in controls:
        position = state[:2].copy()
        velocity = state[2:].copy()
        acceleration = np.array([
            gx*control[0]-dx*velocity[0]+nonlinearity*position[0]**3,
            gy*control[1]-dy*velocity[1]+nonlinearity*position[1]**3,
        ])
        state[:2] = position+cfg.dt*velocity
        state[2:] = velocity+cfg.dt*acceleration
    margins=[]
    for axis in range(2):
        z=np.array([state[axis],state[2+axis]])
        margins.append(BACKUP_RADIUS**2-z@BACKUP_P@z)
    return float(min(margins))


def evaluate_box(
    initial: Array,
    controls: Array,
    box: ParameterBox,
    cfg: ReachabilityConfig,
) -> BoundEvaluation:
    """Propagate a sound interval enclosure for one parameter cell."""

    state_lo = np.asarray(initial, dtype=float) - cfg.initial_radius
    state_hi = np.asarray(initial, dtype=float) + cfg.initial_radius
    lower_margin = min(
        cfg.position_limit - np.max(np.maximum(np.abs(state_lo[:2]), np.abs(state_hi[:2]))),
        cfg.velocity_limit - np.max(np.maximum(np.abs(state_lo[2:]), np.abs(state_hi[2:]))),
    )
    critical_axis = 0
    influence = np.zeros(5)
    stage_margins = [[
        cfg.position_limit - max(abs(state_lo[0]), abs(state_hi[0])),
        cfg.position_limit - max(abs(state_lo[1]), abs(state_hi[1])),
        cfg.velocity_limit - max(abs(state_lo[2]), abs(state_hi[2])),
        cfg.velocity_limit - max(abs(state_lo[3]), abs(state_hi[3])),
    ]]
    for control in controls:
        p_lo, p_hi = state_lo[:2].copy(), state_hi[:2].copy()
        v_lo, v_hi = state_lo[2:].copy(), state_hi[2:].copy()
        next_p_lo = p_lo + cfg.dt * v_lo
        next_p_hi = p_hi + cfg.dt * v_hi
        next_v_lo = np.zeros(2)
        next_v_hi = np.zeros(2)
        for axis, (gain_index, drag_index) in enumerate(((0, 2), (1, 3))):
            gain_lo, gain_hi = _gain_times_control(
                box.lower[gain_index], box.upper[gain_index], control[axis]
            )
            drag_lo, drag_hi = _scalar_interval_product(
                box.lower[drag_index], box.upper[drag_index], v_lo[axis], v_hi[axis]
            )
            cube_lo = p_lo[axis] ** 3
            cube_hi = p_hi[axis] ** 3
            nonlinear_lo, nonlinear_hi = _scalar_interval_product(
                box.lower[4], box.upper[4], cube_lo, cube_hi
            )
            acceleration_lo = gain_lo - drag_hi + nonlinear_lo - cfg.disturbance
            acceleration_hi = gain_hi - drag_lo + nonlinear_hi + cfg.disturbance
            next_v_lo[axis] = v_lo[axis] + cfg.dt * acceleration_lo
            next_v_hi[axis] = v_hi[axis] + cfg.dt * acceleration_hi

            influence[gain_index] += cfg.dt * abs(control[axis])
            influence[drag_index] += cfg.dt * max(abs(v_lo[axis]), abs(v_hi[axis]))
            influence[4] += cfg.dt * max(abs(p_lo[axis]), abs(p_hi[axis])) ** 3

        state_lo = np.concatenate((next_p_lo, next_v_lo))
        state_hi = np.concatenate((next_p_hi, next_v_hi))
        component_margins = np.array(
            [
                cfg.position_limit - max(abs(state_lo[0]), abs(state_hi[0])),
                cfg.position_limit - max(abs(state_lo[1]), abs(state_hi[1])),
                cfg.velocity_limit - max(abs(state_lo[2]), abs(state_hi[2])),
                cfg.velocity_limit - max(abs(state_lo[3]), abs(state_hi[3])),
            ]
        )
        stage_margins.append(component_margins.tolist())
        local_index = int(np.argmin(component_margins))
        if component_margins[local_index] < lower_margin:
            lower_margin = float(component_margins[local_index])
            critical_axis = local_index % 2

    center = 0.5 * (box.lower + box.upper)
    witness_margin = _exact_margin(initial, controls, center, cfg)
    terminal_axis_margins=[]
    final_abs_bounds=[]
    for axis in range(2):
        p_endpoints=(state_lo[axis],state_hi[axis])
        v_endpoints=(state_lo[2+axis],state_hi[2+axis])
        maximum=max(
            np.array([p,v])@BACKUP_P@np.array([p,v])
            for p in p_endpoints for v in v_endpoints
        )
        terminal_axis_margins.append(BACKUP_RADIUS**2-maximum)
        final_abs_bounds.extend((
            max(abs(value) for value in p_endpoints),
            max(abs(value) for value in v_endpoints),
        ))
    # Reorder [px,vx,py,vy] bounds to the physical-state ordering [px,py,vx,vy].
    final_abs_bounds=np.asarray(final_abs_bounds)[[0,2,1,3]]
    global_influence = influence.copy()
    if critical_axis == 0:
        influence[[1, 3]] = 0.0
    else:
        influence[[0, 2]] = 0.0
    return BoundEvaluation(
        lower_margin=float(lower_margin),
        witness_margin=witness_margin,
        critical_axis=critical_axis,
        influence=influence,
        global_influence=global_influence,
        stage_margins=np.asarray(stage_margins, dtype=float),
        terminal_axis_margins=np.asarray(terminal_axis_margins,dtype=float),
        terminal_witness_margin=_exact_terminal_capture_margin(initial,controls,center,cfg),
        final_abs_bounds=final_abs_bounds,
    )


def _split_dimension(
    box: ParameterBox,
    evaluation: BoundEvaluation,
    strategy: str,
    root_width: Array,
) -> int:
    normalized_width = (box.upper - box.lower) / np.maximum(root_width, 1.0e-12)
    splittable = normalized_width > 1.0e-6
    if not np.any(splittable):
        return -1
    if strategy == "uniform":
        candidates = np.flatnonzero(splittable)
        return int(candidates[box.depth % candidates.size])
    if strategy == "widest":
        score = normalized_width.copy()
        score[~splittable] = -np.inf
        return int(np.argmax(score))
    if strategy == "error":
        score = normalized_width * np.maximum(evaluation.global_influence, 1.0e-9)
        score[~splittable] = -np.inf
        return int(np.argmax(score))
    score = normalized_width * np.maximum(evaluation.influence, 1.0e-9)
    score[~splittable] = -np.inf
    return int(np.argmax(score))


def certify_candidate(
    initial: Array,
    controls: Array,
    strategy: str,
    budget: int,
    cfg: ReachabilityConfig,
    require_terminal: bool = False,
) -> CandidateOutcome:
    root = ParameterBox(
        lower=np.asarray(cfg.parameter_lower, dtype=float),
        upper=np.asarray(cfg.parameter_upper, dtype=float),
    )
    root_width = root.upper - root.lower
    leaves: list[tuple[ParameterBox, BoundEvaluation]] = [
        (root, evaluate_box(initial, controls, root, cfg))
    ]
    evaluations = 1
    while True:
        if any(
            evaluation.witness_margin < 0.0
            or (require_terminal and evaluation.terminal_witness_margin < 0.0)
            for _,evaluation in leaves
        ):
            return CandidateOutcome("unsafe", evaluations, min(e.lower_margin for _, e in leaves))
        minimum = min(evaluation.lower_margin for _, evaluation in leaves)
        if require_terminal:
            minimum=min(minimum,min(np.min(e.terminal_axis_margins) for _,e in leaves))
        if minimum >= 0.0:
            return CandidateOutcome("safe", evaluations, minimum)
        if evaluations + 2 > budget:
            return CandidateOutcome("unresolved", evaluations, minimum)
        leaf_index = int(np.argmin([evaluation.lower_margin for _, evaluation in leaves]))
        box, evaluation = leaves.pop(leaf_index)
        dimension = _split_dimension(box, evaluation, strategy, root_width)
        if dimension < 0:
            leaves.append((box, evaluation))
            return CandidateOutcome("unresolved", evaluations, minimum)
        midpoint = 0.5 * (box.lower[dimension] + box.upper[dimension])
        lower_child_upper = box.upper.copy()
        lower_child_upper[dimension] = midpoint
        upper_child_lower = box.lower.copy()
        upper_child_lower[dimension] = midpoint
        children = (
            ParameterBox(box.lower.copy(), lower_child_upper, box.depth + 1),
            ParameterBox(upper_child_lower, box.upper.copy(), box.depth + 1),
        )
        for child in children:
            leaves.append((child, evaluate_box(initial, controls, child, cfg)))
        evaluations += 2


def initialize_certificate(
    alpha: float,
    initial: Array,
    controls: Array,
    cfg: ReachabilityConfig,
    require_terminal: bool = False,
) -> IncrementalCertificate:
    root = ParameterBox(
        lower=np.asarray(cfg.parameter_lower, dtype=float),
        upper=np.asarray(cfg.parameter_upper, dtype=float),
    )
    certificate = IncrementalCertificate(
        alpha=alpha,
        controls=controls,
        leaves=[(root, evaluate_box(initial, controls, root, cfg))],
        require_terminal=require_terminal,
    )
    _refresh_certificate_status(certificate)
    return certificate


def _refresh_certificate_status(certificate: IncrementalCertificate) -> None:
    witness_failure=any(
        evaluation.witness_margin < 0.0
        or (certificate.require_terminal and evaluation.terminal_witness_margin < 0.0)
        for _,evaluation in certificate.leaves
    )
    lower_success=all(
        evaluation.lower_margin>=0.0
        and (not certificate.require_terminal or np.min(evaluation.terminal_axis_margins)>=0.0)
        for _,evaluation in certificate.leaves
    )
    if witness_failure:
        certificate.status = "unsafe"
    elif lower_success:
        certificate.status = "safe"
    else:
        certificate.status = "unresolved"


def _certificate_features(
    certificate: IncrementalCertificate,
    root_width: Array,
) -> tuple[float, float, float]:
    """Return lower bound, normalized resolvability, and best split leverage."""

    lower = min(evaluation.lower_margin for _, evaluation in certificate.leaves)
    witness = min(evaluation.witness_margin for _, evaluation in certificate.leaves)
    if certificate.require_terminal:
        lower=min(lower,min(np.min(e.terminal_axis_margins) for _,e in certificate.leaves))
        witness=min(witness,min(e.terminal_witness_margin for _,e in certificate.leaves))
    enclosure_gap = max(witness - lower, 1.0e-12)
    resolvability = max(witness, 0.0) / enclosure_gap
    leaf_index = int(np.argmin([evaluation.lower_margin for _, evaluation in certificate.leaves]))
    box, evaluation = certificate.leaves[leaf_index]
    normalized_width = (box.upper - box.lower) / np.maximum(root_width, 1.0e-12)
    leverage = float(np.max(normalized_width * np.maximum(evaluation.influence, 1.0e-12)))
    return float(lower), float(resolvability), leverage


def certificate_margin(certificate: IncrementalCertificate) -> float:
    return float(min(e.lower_margin for _, e in certificate.leaves))


def blend_safety_lipschitz(
    initial: Array,
    nominal: Array,
    fallback: Array,
    cfg: ReachabilityConfig,
) -> float:
    """Bound safety-margin variation per unit change of blend coefficient.

    A joint interval propagation over the complete blend family first bounds
    the position domain.  A discrete Gronwall recursion then bounds the state
    deviation induced by changing the blend coefficient while holding every
    admissible parameter and disturbance realization fixed.
    """

    return float(np.max(blend_safety_sensitivities(initial, nominal, fallback, cfg)))


def blend_safety_sensitivities(
    initial: Array,
    nominal: Array,
    fallback: Array,
    cfg: ReachabilityConfig,
) -> Array:
    """Stage- and state-constraint-resolved blend sensitivities."""

    p_lo = np.asarray(initial[:2], dtype=float) - cfg.initial_radius
    p_hi = np.asarray(initial[:2], dtype=float) + cfg.initial_radius
    v_lo = np.asarray(initial[2:], dtype=float) - cfg.initial_radius
    v_hi = np.asarray(initial[2:], dtype=float) + cfg.initial_radius
    parameter_lo = np.asarray(cfg.parameter_lower)
    parameter_hi = np.asarray(cfg.parameter_upper)
    position_bound = float(np.max(np.maximum(np.abs(p_lo), np.abs(p_hi))))
    for nominal_control, fallback_control in zip(nominal, fallback):
        control_lo = np.minimum(nominal_control, fallback_control)
        control_hi = np.maximum(nominal_control, fallback_control)
        next_p_lo = p_lo + cfg.dt * v_lo
        next_p_hi = p_hi + cfg.dt * v_hi
        next_v_lo = np.zeros(2)
        next_v_hi = np.zeros(2)
        for axis, (gain_index, drag_index) in enumerate(((0, 2), (1, 3))):
            gain_products = (
                parameter_lo[gain_index] * control_lo[axis],
                parameter_lo[gain_index] * control_hi[axis],
                parameter_hi[gain_index] * control_lo[axis],
                parameter_hi[gain_index] * control_hi[axis],
            )
            drag_lo, drag_hi = _scalar_interval_product(
                parameter_lo[drag_index], parameter_hi[drag_index], v_lo[axis], v_hi[axis]
            )
            nonlinear_lo, nonlinear_hi = _scalar_interval_product(
                parameter_lo[4], parameter_hi[4], p_lo[axis] ** 3, p_hi[axis] ** 3
            )
            acceleration_lo = min(gain_products) - drag_hi + nonlinear_lo - cfg.disturbance
            acceleration_hi = max(gain_products) - drag_lo + nonlinear_hi + cfg.disturbance
            next_v_lo[axis] = v_lo[axis] + cfg.dt * acceleration_lo
            next_v_hi[axis] = v_hi[axis] + cfg.dt * acceleration_hi
        p_lo, p_hi = next_p_lo, next_p_hi
        v_lo, v_hi = next_v_lo, next_v_hi
        position_bound = max(
            position_bound,
            float(np.max(np.maximum(np.abs(p_lo), np.abs(p_hi)))),
        )

    position_sensitivity = np.zeros(2)
    velocity_sensitivity = np.zeros(2)
    sensitivities = [np.zeros(4)]
    gain_max = parameter_hi[:2]
    drag_max = parameter_hi[2:4]
    nonlinear_slope = 3.0 * parameter_hi[4] * position_bound**2
    for nominal_control, fallback_control in zip(nominal, fallback):
        control_sensitivity = np.abs(nominal_control - fallback_control)
        next_position = position_sensitivity + cfg.dt * velocity_sensitivity
        next_velocity = velocity_sensitivity + cfg.dt * (
            gain_max * control_sensitivity
            + drag_max * velocity_sensitivity
            + nonlinear_slope * position_sensitivity
        )
        position_sensitivity = next_position
        velocity_sensitivity = next_velocity
        sensitivities.append(
            np.concatenate((position_sensitivity, velocity_sensitivity))
        )
    return np.asarray(sensitivities, dtype=float)


def certificate_transport_extension(
    certificate: IncrementalCertificate,
    sensitivities: Array,
) -> float:
    """Certify an increment by matching each margin to its own sensitivity."""

    margins = np.min(
        np.stack([evaluation.stage_margins for _, evaluation in certificate.leaves]),
        axis=0,
    )
    mask = sensitivities > 1.0e-14
    if not np.any(mask):
        return 1.0 - certificate.alpha
    radius = float(np.min(margins[mask] / sensitivities[mask]))
    return max(0.0, min(1.0 - certificate.alpha, radius))


def terminal_transport_extension(
    certificate: IncrementalCertificate,
    terminal_sensitivity: Array,
) -> float:
    """Certify a blend increment while preserving terminal-set containment."""

    radii=[]
    for _,evaluation in certificate.leaves:
        for axis in range(2):
            margin=float(evaluation.terminal_axis_margins[axis])
            state_bound=np.array([
                evaluation.final_abs_bounds[axis],
                evaluation.final_abs_bounds[2+axis],
            ])
            sensitivity=np.array([
                terminal_sensitivity[axis],
                terminal_sensitivity[2+axis],
            ])
            linear=float(2.0*(np.abs(BACKUP_P)@state_bound)@sensitivity)
            quadratic=float(sensitivity@np.abs(BACKUP_P)@sensitivity)
            if quadratic>1e-16:
                root=(-linear+np.sqrt(max(0.0,linear**2+4.0*quadratic*margin)))/(2.0*quadratic)
            elif linear>1e-16:
                root=margin/linear
            else:
                root=np.inf
            radii.append(max(0.0,float(root)))
    return max(0.0,min(1.0-certificate.alpha,float(min(radii))))


def global_lipschitz_extension(
    certificate: IncrementalCertificate,
    sensitivities: Array,
) -> float:
    """Global safety-radius baseline using one margin and one Lipschitz bound."""

    margin=min(e.lower_margin for _,e in certificate.leaves)
    lipschitz=float(np.max(sensitivities))
    if certificate.require_terminal:
        margin=min(
            margin,
            min(np.min(e.terminal_axis_margins) for _,e in certificate.leaves),
        )
        terminal_sensitivity=sensitivities[-1]
        for _,evaluation in certificate.leaves:
            for axis in range(2):
                local_sensitivity=np.array([
                    terminal_sensitivity[axis],terminal_sensitivity[2+axis]
                ])
                domain_bound=np.array([
                    evaluation.final_abs_bounds[axis],
                    evaluation.final_abs_bounds[2+axis],
                ])+local_sensitivity*(1.0-certificate.alpha)
                terminal_lipschitz=float(
                    2.0*(np.abs(BACKUP_P)@domain_bound)@local_sensitivity
                )
                lipschitz=max(lipschitz,terminal_lipschitz)
    return max(0.0,min(1.0-certificate.alpha,margin/max(lipschitz,1e-12)))


def refine_certificate_once(
    certificate: IncrementalCertificate,
    initial: Array,
    dimension_strategy: str,
    cfg: ReachabilityConfig,
) -> int:
    """Perform one sound binary refinement and return its propagation cost."""

    if certificate.status != "unresolved":
        return 0
    root_width = np.asarray(cfg.parameter_upper) - np.asarray(cfg.parameter_lower)
    leaf_index = int(
        np.argmin([evaluation.lower_margin for _, evaluation in certificate.leaves])
    )
    box, evaluation = certificate.leaves.pop(leaf_index)
    dimension = _split_dimension(box, evaluation, dimension_strategy, root_width)
    if dimension < 0:
        certificate.leaves.append((box, evaluation))
        return 0
    midpoint = 0.5 * (box.lower[dimension] + box.upper[dimension])
    lower_child_upper = box.upper.copy()
    lower_child_upper[dimension] = midpoint
    upper_child_lower = box.lower.copy()
    upper_child_lower[dimension] = midpoint
    children = (
        ParameterBox(box.lower.copy(), lower_child_upper, box.depth + 1),
        ParameterBox(upper_child_lower, box.upper.copy(), box.depth + 1),
    )
    for child in children:
        certificate.leaves.append(
            (child, evaluate_box(initial, certificate.controls, child, cfg))
        )
    certificate.evaluations += 2
    _refresh_certificate_status(certificate)
    return 2


def anytime_joint_filter(
    initial: Array,
    target: Array,
    scheduler: str,
    budget: int,
    cfg: ReachabilityConfig,
    require_terminal: bool = False,
    time_limit: float | None = None,
) -> dict[str, float | int | str]:
    """Allocate a shared propagation budget across all candidate continuations.

    ``portfolio_uniform`` cycles through unresolved candidates and uncertainty
    dimensions. ``constraint_directed`` prioritizes the candidate estimated to
    need the least enclosure-gap reduction. ``certificate_transport`` uses the
    identical scheduler, so its effect is isolated to certificate reuse.
    """

    start = perf_counter()
    deadline = float('inf') if time_limit is None else start + max(0.0, time_limit)
    nominal, fallback = nominal_and_fallback_sequences(initial, target, cfg)
    all_candidates = candidate_sequences(initial, target, cfg)
    candidates = all_candidates[:-1]
    sensitivity_start = perf_counter()
    transport_sensitivities = (blend_safety_sensitivities(initial, nominal, fallback, cfg)
        if scheduler in ('certificate_transport', 'global_transport') else None)
    sensitivity_seconds = perf_counter() - sensitivity_start
    certificates: list[IncrementalCertificate] = []
    used = 0
    best_alpha = 0.0
    for alpha, controls in candidates:
        if used >= budget or perf_counter() >= deadline:
            break
        certificate = initialize_certificate(
            alpha, initial, controls, cfg, require_terminal=require_terminal
        )
        certificates.append(certificate)
        used += 1
        if perf_counter() > deadline:
            break
        if certificate.status == "safe":
            certified_alpha = alpha
            if scheduler in ("certificate_transport","global_transport"):
                if scheduler=="global_transport":
                    extension=global_lipschitz_extension(
                        certificate,transport_sensitivities
                    )
                else:
                    extension=certificate_transport_extension(
                        certificate, transport_sensitivities
                    )
                    if require_terminal:
                        extension=min(
                            extension,
                            terminal_transport_extension(
                                certificate,transport_sensitivities[-1]
                            ),
                        )
                certified_alpha = min(
                    1.0,
                    alpha+extension,
                )
            if perf_counter() <= deadline:
                best_alpha = max(best_alpha, certified_alpha)

    root_width = np.asarray(cfg.parameter_upper) - np.asarray(cfg.parameter_lower)
    cursor = 0
    while used + 2 <= budget and perf_counter() < deadline:
        unresolved = [
            certificate
            for certificate in certificates
            if certificate.status == "unresolved" and certificate.alpha > best_alpha
        ]
        if not unresolved:
            break
        if scheduler == "portfolio_uniform":
            certificate = unresolved[cursor % len(unresolved)]
            cursor += 1
            dimension_strategy = "uniform"
        else:
            scores = []
            for certificate in unresolved:
                _, resolvability, leverage = _certificate_features(
                    certificate, root_width
                )
                if scheduler in ("constraint_directed", "certificate_transport", "global_transport"):
                    score = resolvability * leverage
                elif scheduler == "value_directed":
                    action_value = certificate.alpha - best_alpha
                    score = action_value * resolvability * leverage
                else:
                    raise ValueError(f"Unknown scheduler: {scheduler}")
                scores.append(score)
            certificate = unresolved[int(np.argmax(scores))]
            dimension_strategy = "objective"
        cost = refine_certificate_once(
            certificate, initial, dimension_strategy, cfg
        )
        if cost == 0:
            certificate.status = "stalled"
            continue
        used += cost
        if perf_counter() > deadline:
            break
        if certificate.status == "safe":
            certified_alpha = certificate.alpha
            if scheduler in ("certificate_transport","global_transport"):
                if scheduler=="global_transport":
                    extension=global_lipschitz_extension(
                        certificate,transport_sensitivities
                    )
                else:
                    extension=certificate_transport_extension(
                        certificate,transport_sensitivities
                    )
                    if require_terminal:
                        extension=min(
                            extension,
                            terminal_transport_extension(
                                certificate,transport_sensitivities[-1]
                            ),
                        )
                certified_alpha = min(
                    1.0,
                    certificate.alpha+extension,
                )
            if perf_counter() <= deadline:
                best_alpha = max(best_alpha, certified_alpha)

    return {
        "strategy": scheduler,
        "budget": budget,
        "selected_alpha": best_alpha,
        "intervention": 1.0 - best_alpha,
        "fallback": int(best_alpha == 0.0),
        "evaluations": used,
        "sensitivity_seconds": sensitivity_seconds,
        "wall_time_seconds": perf_counter() - start,
    }


def nominal_and_fallback_sequences(
    initial: Array, target: Array, cfg: ReachabilityConfig
) -> tuple[Array, Array]:
    """Generate matched open-loop nominal and conservative continuations."""

    nominal_state = np.asarray(initial, dtype=float).copy()
    safe_state = nominal_state.copy()
    nominal_controls = []
    safe_controls = []
    for _ in range(cfg.horizon):
        nominal = np.clip(
            8.0 * (target - nominal_state[:2]) - 4.8 * nominal_state[2:],
            -cfg.control_limit,
            cfg.control_limit,
        )
        fallback = np.clip(
            -7.0 * safe_state[:2] - 5.2 * safe_state[2:],
            -cfg.control_limit,
            cfg.control_limit,
        )
        nominal_controls.append(nominal)
        safe_controls.append(fallback)
        nominal_acceleration = nominal - 0.22 * nominal_state[2:] + 0.25 * nominal_state[:2] ** 3
        safe_acceleration = fallback - 0.22 * safe_state[2:] + 0.25 * safe_state[:2] ** 3
        nominal_state[:2] += cfg.dt * nominal_state[2:]
        nominal_state[2:] += cfg.dt * nominal_acceleration
        safe_state[:2] += cfg.dt * safe_state[2:]
        safe_state[2:] += cfg.dt * safe_acceleration
    return np.asarray(nominal_controls), np.asarray(safe_controls)


def candidate_sequences(initial: Array, target: Array, cfg: ReachabilityConfig):
    nominal, fallback = nominal_and_fallback_sequences(initial, target, cfg)
    blend = (1.0, 0.82, 0.64, 0.46, 0.28, 0.0)
    return [(alpha, alpha * nominal + (1.0 - alpha) * fallback) for alpha in blend]


def anytime_filter(
    initial: Array,
    target: Array,
    strategy: str,
    budget: int,
    cfg: ReachabilityConfig,
    require_terminal: bool = False,
) -> dict[str, float | int | str]:
    candidates = candidate_sequences(initial, target, cfg)
    fallback_alpha, fallback_controls = candidates[-1]
    # The fallback is treated as a retained offline certificate.  Runtime
    # evaluations are spent only on less invasive candidates.
    used = 0
    selected_alpha = fallback_alpha
    selected_status = "fallback"
    for alpha, controls in candidates[:-1]:
        remaining = budget - used
        if remaining < 1:
            break
        outcome = certify_candidate(
            initial, controls, strategy, remaining, cfg,
            require_terminal=require_terminal,
        )
        used += outcome.evaluations
        if outcome.status == "safe":
            selected_alpha = alpha
            selected_status = "certified"
            break
        if outcome.status == "unresolved":
            break
    return {
        "strategy": strategy,
        "budget": budget,
        "selected_alpha": selected_alpha,
        "intervention": 1.0 - selected_alpha,
        "fallback": int(selected_status == "fallback"),
        "evaluations": used,
    }


def fixed_precision_filter(
    initial: Array,
    target: Array,
    per_candidate_budget: int,
    cfg: ReachabilityConfig,
    require_terminal: bool = False,
) -> dict[str, float | int | str]:
    """Reachability-monitored predictive filter with fixed candidate precision."""

    used = 0
    for alpha, controls in candidate_sequences(initial, target, cfg)[:-1]:
        outcome = certify_candidate(
            initial, controls, "uniform", per_candidate_budget, cfg,
            require_terminal=require_terminal,
        )
        used += outcome.evaluations
        if outcome.status == "safe":
            return {
                "strategy": "fixed_precision_psf",
                "budget": per_candidate_budget,
                "selected_alpha": alpha,
                "intervention": 1.0-alpha,
                "fallback": 0,
                "evaluations": used,
            }
    return {
        "strategy": "fixed_precision_psf",
        "budget": per_candidate_budget,
        "selected_alpha": 0.0,
        "intervention": 1.0,
        "fallback": 1,
        "evaluations": used,
    }
