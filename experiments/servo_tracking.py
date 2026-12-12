"""Closed-loop evaluation on the coupled four-axis mechanical servo."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from joint_servo_reachability import ServoConfig, filter_control, sequences  # noqa: E402


def target_at(t, phase):
    amplitude = np.array([0.88, 0.85, 0.87, 0.84])
    frequency = np.array([0.78, 0.92, 1.06, 1.18])
    phase_vector = phase + np.array([0.0, 0.4, 0.8, 1.2])
    return amplitude*np.sin(frequency*t+phase_vector)


def plant_step(state, control, parameters, disturbance, cfg):
    n = cfg.axes
    q, velocity = state[:n].copy(), state[n:].copy()
    gains = parameters[:n]; damping = parameters[n:2*n]
    coupling, nonlinear = parameters[-2:]
    lap = np.empty(n)
    lap[0] = q[1]-q[0]; lap[-1] = q[-2]-q[-1]
    lap[1:-1] = q[:-2]-2*q[1:-1]+q[2:]
    acceleration = gains*control-damping*velocity+coupling*lap+nonlinear*q**3+disturbance
    next_state = state.copy()
    next_state[:n] = q+cfg.dt*velocity
    next_state[n:] = velocity+cfg.dt*acceleration
    return next_state


def margin(state, cfg):
    n = cfg.axes
    return float(min(cfg.position_limit-np.max(np.abs(state[:n])), cfg.velocity_limit-np.max(np.abs(state[n:]))))


def main():
    cfg = replace(
        ServoConfig(), horizon=16, position_limit=0.90, velocity_limit=1.45
    )
    strategies = ("uniform", "error", "constraint", "global_transport", "fixed_precision", "transport")
    master = np.random.default_rng(20261113)
    episodes = []
    for episode in range(32):
        initial = np.concatenate((master.uniform(-0.52, 0.52, cfg.axes), master.uniform(-0.24, 0.24, cfg.axes)))
        parameters = master.uniform(np.asarray(cfg.parameter_lower), np.asarray(cfg.parameter_upper))
        disturbances = master.uniform(-cfg.disturbance, cfg.disturbance, (72, cfg.axes))
        phase = float(master.uniform(-np.pi, np.pi))
        episodes.append((episode, initial, parameters, disturbances, phase))
    rows = []
    for strategy in strategies:
        for episode, initial, parameters, disturbances, phase in episodes:
            state = initial.copy(); errors=[]; interventions=[]; energies=[]; margins=[margin(state,cfg)]; fallbacks=0; evaluations=[]
            for step in range(72):
                target = target_at(step*cfg.dt, phase)
                result = filter_control(state, target, strategy, 32, cfg)
                alpha = result["selected_alpha"]
                nominal, fallback, _ = sequences(state, target, cfg)
                control = (alpha*nominal+(1-alpha)*fallback)[0]
                state = plant_step(state, control, parameters, disturbances[step], cfg)
                errors.append(float(np.linalg.norm(state[:cfg.axes]-target)))
                interventions.append(1-alpha); energies.append(float(np.dot(control,control))); margins.append(margin(state,cfg))
                fallbacks += result["fallback"]; evaluations.append(result["evaluations"])
            rows.append({
                "strategy":strategy, "episode":episode,
                "tracking_rmse":float(np.sqrt(np.mean(np.square(errors)))),
                "mean_intervention":float(np.mean(interventions)),
                "control_energy":float(cfg.dt*np.sum(energies)),
                "minimum_margin":float(np.min(margins)),
                "violating_steps":int(np.sum(np.asarray(margins)<-1e-10)),
                "fallback_steps":fallbacks,
                "mean_evaluations":float(np.mean(evaluations)),
            })
        selected=[r for r in rows if r["strategy"]==strategy]
        print(
            f"strategy={strategy:10s} rmse={np.mean([r['tracking_rmse'] for r in selected]):.4f} "
            f"intervention={np.mean([r['mean_intervention'] for r in selected]):.4f} "
            f"energy={np.mean([r['control_energy'] for r in selected]):.3f} "
            f"min_margin={min(r['minimum_margin'] for r in selected):.4f} "
            f"violations={sum(r['violating_steps'] for r in selected)} "
            f"fallback={sum(r['fallback_steps'] for r in selected)} "
            f"evaluations={np.mean([r['mean_evaluations'] for r in selected]):.2f}"
        )
    proposed = {row["episode"]: row for row in rows if row["strategy"] == "transport"}
    for baseline in strategies[:-1]:
        comparison = {row["episode"]: row for row in rows if row["strategy"] == baseline}
        for metric in ("tracking_rmse", "mean_intervention"):
            difference = np.asarray([
                proposed[index][metric] - comparison[index][metric]
                for index in sorted(proposed)
            ])
            nonzero = difference[np.abs(difference) > 1e-14]
            pvalue = 1.0 if nonzero.size == 0 else float(wilcoxon(nonzero).pvalue)
            print(
                f"vs={baseline:16s} metric={metric:17s} "
                f"delta={difference.mean():+.6f} "
                f"better={int(np.sum(difference < -1e-12))}/{difference.size} "
                f"p={pvalue:.3e}"
            )
    output=ROOT/"results"/"servo_tracking"; output.mkdir(parents=True, exist_ok=True)
    with (output/"episode_results.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(key for row in rows for key in row))); writer.writeheader(); writer.writerows(rows)


if __name__=="__main__":
    main()
