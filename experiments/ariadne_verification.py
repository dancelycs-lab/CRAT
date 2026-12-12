"""Independent certificate-transport validation with the official Ariadne engine.

This experiment deliberately does not call the in-house interval propagator.  It
constructs the same uncertain discrete-time plant as an Ariadne ``IteratedMap``
and obtains upper reachable enclosures from Ariadne 2.5.3.  Parameter variables
are constant along a rollout, whereas one independent disturbance variable per
axis and prediction step represents the admissible disturbance sequence.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np


try:
    from pyariadne import (  # type: ignore
        Integer,
        IteratedMap,
        IteratedMapEvolver,
        RealExpressionBoundedConstraintSet,
        RealVariable,
        Semantics,
        dy_,
        next as ariadne_next,
    )
except ImportError as exc:  # pragma: no cover - environment diagnostic
    raise SystemExit(
        "pyariadne is unavailable. Set PYTHONPATH and LD_LIBRARY_PATH to the "
        "official Ariadne package before running this experiment."
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    blend_safety_sensitivities,
    candidate_sequences,
    nominal_and_fallback_sequences,
)


@dataclass(frozen=True)
class AriadneVariables:
    x: object
    y: object
    vx: object
    vy: object
    gx: object
    gy: object
    dx: object
    dy: object
    nonlinearity: object
    wx: tuple[object, ...]
    wy: tuple[object, ...]

    @property
    def physical(self) -> tuple[object, ...]:
        return (self.x, self.y, self.vx, self.vy)

    @property
    def parameters(self) -> tuple[object, ...]:
        return (self.gx, self.gy, self.dx, self.dy, self.nonlinearity)

    @property
    def all(self) -> tuple[object, ...]:
        return self.physical + self.parameters + self.wx + self.wy


def make_variables(horizon: int) -> AriadneVariables:
    return AriadneVariables(
        x=RealVariable("x"),
        y=RealVariable("y"),
        vx=RealVariable("vx"),
        vy=RealVariable("vy"),
        gx=RealVariable("gx"),
        gy=RealVariable("gy"),
        dx=RealVariable("dx"),
        dy=RealVariable("dy"),
        nonlinearity=RealVariable("eta"),
        wx=tuple(RealVariable(f"wx{k}") for k in range(horizon)),
        wy=tuple(RealVariable(f"wy{k}") for k in range(horizon)),
    )


def bounded(variable, lower: float, upper: float):
    return (dy_(float(lower)) <= variable) & (variable <= dy_(float(upper)))


def initial_set(
    variables: AriadneVariables,
    state: np.ndarray,
    cfg: ReachabilityConfig,
):
    intervals = [
        bounded(variable, value - cfg.initial_radius, value + cfg.initial_radius)
        for variable, value in zip(variables.physical, state)
    ]
    intervals.extend(
        bounded(variable, lower, upper)
        for variable, lower, upper in zip(
            variables.parameters, cfg.parameter_lower, cfg.parameter_upper
        )
    )
    intervals.extend(
        bounded(variable, -cfg.disturbance, cfg.disturbance)
        for variable in variables.wx + variables.wy
    )
    return RealExpressionBoundedConstraintSet(intervals, [])


def one_step_map(
    variables: AriadneVariables,
    control: np.ndarray,
    step: int,
    cfg: ReachabilityConfig,
):
    dt = dy_(cfg.dt)
    ux = dy_(float(control[0]))
    uy = dy_(float(control[1]))
    update = {
        ariadne_next(variables.x): variables.x + dt * variables.vx,
        ariadne_next(variables.y): variables.y + dt * variables.vy,
        ariadne_next(variables.vx): variables.vx
        + dt
        * (
            variables.gx * ux
            - variables.dx * variables.vx
            + variables.nonlinearity * variables.x * variables.x * variables.x
            + variables.wx[step]
        ),
        ariadne_next(variables.vy): variables.vy
        + dt
        * (
            variables.gy * uy
            - variables.dy * variables.vy
            + variables.nonlinearity * variables.y * variables.y * variables.y
            + variables.wy[step]
        ),
    }
    for variable in variables.parameters + variables.wx + variables.wy:
        update[ariadne_next(variable)] = variable
    return IteratedMap(update)


def endpoint(interval, upper: bool) -> float:
    bound = interval.upper_bound() if upper else interval.lower_bound()
    return float(bound.raw().get_d())


def enclosure_margins(enclosure, variables: AriadneVariables, cfg: ReachabilityConfig) -> np.ndarray:
    box = enclosure.bounding_box()
    margins = []
    for variable, limit in zip(
        variables.physical,
        (cfg.position_limit, cfg.position_limit, cfg.velocity_limit, cfg.velocity_limit),
    ):
        interval = box[variable]
        magnitude = max(abs(endpoint(interval, False)), abs(endpoint(interval, True)))
        margins.append(limit - magnitude)
    return np.asarray(margins, dtype=float)


def ariadne_margins(
    state: np.ndarray,
    controls: np.ndarray,
    cfg: ReachabilityConfig,
    variables: AriadneVariables,
) -> tuple[float, np.ndarray, object]:
    current = initial_set(variables, state, cfg)
    stage_margins = [np.array([
        cfg.position_limit - abs(state[0]) - cfg.initial_radius,
        cfg.position_limit - abs(state[1]) - cfg.initial_radius,
        cfg.velocity_limit - abs(state[2]) - cfg.initial_radius,
        cfg.velocity_limit - abs(state[3]) - cfg.initial_radius,
    ])]
    for step, control in enumerate(controls):
        evolver = IteratedMapEvolver(one_step_map(variables, control, step, cfg))
        orbit = evolver.orbit(current, Integer(1), Semantics.UPPER)
        current = orbit.final()[0]
        stage_margins.append(enclosure_margins(current, variables, cfg))
    stage_array = np.asarray(stage_margins, dtype=float)
    return float(np.min(stage_array)), stage_array, current


def capture_margin(enclosure, variables: AriadneVariables) -> float:
    """Conservative terminal backup-set margin from an Ariadne bounding box."""

    with (ROOT/"results"/"capture_set"/"certificate.csv").open("r",encoding="utf-8") as handle:
        certificate=next(csv.DictReader(handle))
    p_matrix=np.array([
        [float(certificate["p11"]),float(certificate["p12"])],
        [float(certificate["p12"]),float(certificate["p22"])],
    ])
    radius=float(certificate["certified_capture_radius"])
    box=enclosure.bounding_box(); margins=[]
    for position,velocity in ((variables.x,variables.vx),(variables.y,variables.vy)):
        pi=box[position];vi=box[velocity]
        maximum=max(
            np.array([p,v])@p_matrix@np.array([p,v])
            for p in (endpoint(pi,False),endpoint(pi,True))
            for v in (endpoint(vi,False),endpoint(vi,True))
        )
        margins.append(radius**2-maximum)
    return float(min(margins))


def capture_extension(enclosure, variables: AriadneVariables, sensitivity: np.ndarray) -> float:
    """Certified blend increment that preserves terminal-set inclusion."""

    with (ROOT/"results"/"capture_set"/"certificate.csv").open("r",encoding="utf-8") as handle:
        certificate=next(csv.DictReader(handle))
    p_matrix=np.array([
        [float(certificate["p11"]),float(certificate["p12"])],
        [float(certificate["p12"]),float(certificate["p22"])],
    ])
    radius=float(certificate["certified_capture_radius"])
    box=enclosure.bounding_box(); radii=[]
    for position,velocity,indices in (
        (variables.x,variables.vx,(0,2)),
        (variables.y,variables.vy,(1,3)),
    ):
        pi=box[position];vi=box[velocity]
        p_endpoints=(endpoint(pi,False),endpoint(pi,True))
        v_endpoints=(endpoint(vi,False),endpoint(vi,True))
        maximum=max(
            np.array([p,v])@p_matrix@np.array([p,v])
            for p in p_endpoints for v in v_endpoints
        )
        margin=radius**2-maximum
        state_bound=np.array([
            max(abs(value) for value in p_endpoints),
            max(abs(value) for value in v_endpoints),
        ])
        local_sensitivity=np.asarray(sensitivity)[list(indices)]
        linear=float(2.0*(np.abs(p_matrix)@state_bound)@local_sensitivity)
        quadratic=float(local_sensitivity@np.abs(p_matrix)@local_sensitivity)
        if quadratic>1e-16:
            root=(-linear+np.sqrt(max(0.0,linear**2+4.0*quadratic*margin)))/(2.0*quadratic)
        elif linear>1e-16:
            root=margin/linear
        else:
            root=np.inf
        radii.append(max(0.0,float(root)))
    return float(min(radii))


def select_actions(
    state: np.ndarray,
    target: np.ndarray,
    cfg: ReachabilityConfig,
    variables: AriadneVariables,
):
    nominal, fallback = nominal_and_fallback_sequences(state, target, cfg)
    sensitivities = blend_safety_sensitivities(state, nominal, fallback, cfg)
    rows = []
    fixed_alpha = 0.0
    recursive_fixed_alpha = 0.0
    recursive_transported_alpha = 0.0
    transported_alpha = 0.0
    for alpha, controls in candidate_sequences(state, target, cfg):
        margin, stage_margins, candidate_final = ariadne_margins(state, controls, cfg, variables)
        candidate_capture=capture_margin(candidate_final,variables)
        safe = margin >= 0.0
        if safe:
            fixed_alpha = max(fixed_alpha, alpha)
            if candidate_capture >= 0.0:
                recursive_fixed_alpha=max(recursive_fixed_alpha,alpha)
            mask = sensitivities > 1.0e-14
            extension = (
                1.0 - alpha
                if not np.any(mask)
                else float(np.min(stage_margins[mask] / sensitivities[mask]))
            )
            transported_alpha = max(
                transported_alpha,
                min(1.0, alpha + max(0.0, extension)),
            )
            if candidate_capture>=0.0:
                recursive_transported_alpha=max(
                    recursive_transported_alpha,
                    min(
                        1.0,
                        alpha+max(
                            0.0,
                            min(
                                extension,
                                capture_extension(candidate_final,variables,sensitivities[-1]),
                            ),
                        ),
                    ),
                )
        rows.append((alpha, margin, candidate_capture, safe))
    transported_controls = (
        transported_alpha * nominal + (1.0 - transported_alpha) * fallback
    )
    transported_margin, _, transported_final = ariadne_margins(
        state, transported_controls, cfg, variables
    )
    transported_capture_margin=capture_margin(transported_final,variables)
    recursive_controls=(
        recursive_transported_alpha*nominal
        +(1.0-recursive_transported_alpha)*fallback
    )
    recursive_margin,_,recursive_final=ariadne_margins(
        state,recursive_controls,cfg,variables
    )
    recursive_capture_margin=capture_margin(recursive_final,variables)
    return (
        fixed_alpha,
        recursive_fixed_alpha,
        recursive_transported_alpha,
        transported_alpha,
        transported_margin,
        transported_capture_margin,
        recursive_margin,
        recursive_capture_margin,
        float(np.max(sensitivities)),
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()

    cfg = ReachabilityConfig()
    variables = make_variables(cfg.horizon)
    rng = np.random.default_rng(args.seed)
    summary_rows: list[dict[str, float | int]] = []
    candidate_rows: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for query in range(args.queries):
        state = np.concatenate(
            (rng.uniform(-0.78, 0.78, 2), rng.uniform(-0.40, 0.40, 2))
        )
        target = rng.uniform(-0.92, 0.92, 2)
        fixed, recursive_fixed, recursive_transported, transported, transported_margin, transported_capture_margin, recursive_margin, recursive_capture_margin, lipschitz, rows = select_actions(
            state, target, cfg, variables
        )
        summary_rows.append(
            {
                "query": query,
                "fixed_alpha": fixed,
                "recursive_fixed_alpha": recursive_fixed,
                "recursive_transported_alpha": recursive_transported,
                "transported_alpha": transported,
                "fixed_intervention": 1.0 - fixed,
                "transported_intervention": 1.0 - transported,
                "transported_ariadne_margin": transported_margin,
                "transported_capture_margin": transported_capture_margin,
                "recursive_ariadne_margin": recursive_margin,
                "recursive_capture_margin": recursive_capture_margin,
                "lipschitz": lipschitz,
            }
        )
        for alpha, margin, candidate_capture, safe in rows:
            candidate_rows.append(
                {
                    "query": query,
                    "alpha": alpha,
                    "ariadne_lower_margin": margin,
                    "ariadne_capture_margin": candidate_capture,
                    "safe": int(safe),
                }
            )
        print(
            f"query={query:02d} fixed={fixed:.4f} recursive={recursive_fixed:.4f}->{recursive_transported:.4f} transported={transported:.4f} "
            f"gain={transported-fixed:.4f} margin={transported_margin:.5f} "
            f"capture={transported_capture_margin:.5f}",
            flush=True,
        )

    output = ROOT / "results" / "ariadne_verification"
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("query_results.csv", summary_rows),
        ("candidate_margins.csv", candidate_rows),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)

    fixed_intervention = np.array([row["fixed_intervention"] for row in summary_rows])
    recursive_fixed=np.array([1.0-row["recursive_fixed_alpha"] for row in summary_rows])
    recursive_transported=np.array([1.0-row["recursive_transported_alpha"] for row in summary_rows])
    transported_intervention = np.array(
        [row["transported_intervention"] for row in summary_rows]
    )
    gains = fixed_intervention - transported_intervention
    transported_margins = np.array(
        [row["transported_ariadne_margin"] for row in summary_rows]
    )
    capture_margins=np.array([row["transported_capture_margin"] for row in summary_rows])
    recursive_safety=np.array([row["recursive_ariadne_margin"] for row in summary_rows])
    recursive_capture=np.array([row["recursive_capture_margin"] for row in summary_rows])
    elapsed = time.perf_counter() - started
    print("\nAriadne 2.5.3 independent-engine summary")
    print(f"queries={args.queries} elapsed_s={elapsed:.2f}")
    print(f"fixed_intervention={fixed_intervention.mean():.6f}")
    print(f"recursive_fixed_intervention={recursive_fixed.mean():.6f}")
    print(f"recursive_transported_intervention={recursive_transported.mean():.6f}")
    print(f"recursive_fallbacks={int(np.sum(recursive_fixed >= 1.0-1e-12))}/{args.queries}")
    print(f"transported_intervention={transported_intervention.mean():.6f}")
    print(
        f"transport_better={int(np.sum(gains > 1e-12))}/{args.queries} "
        f"equal={int(np.sum(np.abs(gains) <= 1e-12))}/{args.queries} "
        f"worse={int(np.sum(gains < -1e-12))}/{args.queries}"
    )
    print(f"mean_intervention_reduction={gains.mean():.6f}")
    print(
        f"transported_safe={int(np.sum(transported_margins >= 0.0))}/{args.queries} "
        f"minimum_transported_margin={transported_margins.min():.9f}"
    )
    print(
        f"terminal_capture={int(np.sum(capture_margins >= 0.0))}/{args.queries} "
        f"minimum_capture_margin={capture_margins.min():.9f}"
    )
    print(
        f"recursive_transport_safe={int(np.sum((recursive_safety>=0.0)&(recursive_capture>=0.0)))}/{args.queries} "
        f"minimum_recursive_safety={recursive_safety.min():.9f} "
        f"minimum_recursive_capture={recursive_capture.min():.9f}"
    )
    if np.any(transported_margins < 0.0):
        raise SystemExit("Official-engine validation failed: an unsafe transported action was found.")
    if np.any((recursive_safety<0.0)|(recursive_capture<0.0)):
        raise SystemExit("Recursive certificate transport failed independent validation.")


if __name__ == "__main__":
    main()
