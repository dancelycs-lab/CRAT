"""Closed-loop comparison with retained suffixes and terminal capture enforced."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,anytime_filter,anytime_joint_filter,candidate_sequences,
    certify_candidate,fixed_precision_filter,nominal_and_fallback_sequences,
)
from plant_utils import step_plant,safety_margin  # noqa: E402


METHODS=("asv_uniform","ara_error","cdra_constraint","fagil_global_lipschitz","fixed_precision_psf","proposed_transport")
CONTROL_ENDPOINTS=("unfiltered_nominal","backup_only")
BACKUP_KP=2.169231222772;BACKUP_KV=1.381007738310


def reference(t,phase):
    return np.array([0.90*np.sin(0.55*t+phase),0.88*np.sin(0.72*t+0.6*phase)])


def filter_result(method,state,target,cfg):
    if method=="asv_uniform":return anytime_filter(state,target,"uniform",32,cfg,require_terminal=True)
    if method=="ara_error":return anytime_filter(state,target,"error",32,cfg,require_terminal=True)
    if method=="cdra_constraint":return anytime_joint_filter(state,target,"constraint_directed",32,cfg,require_terminal=True)
    if method=="fagil_global_lipschitz":return anytime_joint_filter(state,target,"global_transport",32,cfg,require_terminal=True)
    if method=="fixed_precision_psf":return fixed_precision_filter(state,target,64,cfg,require_terminal=True)
    return anytime_joint_filter(state,target,"certificate_transport",32,cfg,require_terminal=True)


def main():
    cfg=ReachabilityConfig();rng=np.random.default_rng(20261125);episodes=[]
    while len(episodes)<24:
        initial=np.concatenate((rng.uniform(-0.68,0.68,2),rng.uniform(-0.32,0.32,2)))
        parameters=rng.uniform(cfg.parameter_lower,cfg.parameter_upper)
        disturbances=rng.uniform(-cfg.disturbance,cfg.disturbance,(64,2))
        phase=float(rng.uniform(-np.pi,np.pi));target=reference(0.0,phase)
        fallback=candidate_sequences(initial,target,cfg)[-1][1]
        if certify_candidate(initial,fallback,"objective",256,cfg,require_terminal=True).status=="safe":
            episodes.append((initial,parameters,disturbances,phase,fallback))
    rows=[]
    for method in METHODS+CONTROL_ENDPOINTS:
        for episode,(initial,parameters,disturbances,phase,initial_fallback) in enumerate(episodes):
            state=initial.copy();retained=initial_fallback.copy();errors=[];interventions=[];energy=[];margins=[safety_margin(state,cfg)];evaluations=[];retained_steps=0
            for step in range(64):
                target=reference(step*cfg.dt,phase)
                if method in CONTROL_ENDPOINTS:
                    nominal,fallback=nominal_and_fallback_sequences(state,target,cfg)
                    alpha=1.0 if method=="unfiltered_nominal" else 0.0
                    control=nominal[0] if method=="unfiltered_nominal" else fallback[0]
                    evaluations.append(0)
                else:
                    result=filter_result(method,state,target,cfg)
                    alpha=float(result["selected_alpha"])
                    if alpha>0.0:
                        nominal,fallback=nominal_and_fallback_sequences(state,target,cfg)
                        sequence=alpha*nominal+(1.0-alpha)*fallback
                        control=sequence[0];retained=sequence[1:].copy();evaluations.append(result["evaluations"])
                    elif retained.size:
                        control=retained[0];retained=retained[1:];retained_steps+=1;evaluations.append(result["evaluations"])
                    else:
                        control=np.clip(-BACKUP_KP*state[:2]-BACKUP_KV*state[2:],-cfg.control_limit,cfg.control_limit)
                        retained_steps+=1;evaluations.append(result["evaluations"])
                state=step_plant(state,control,parameters,disturbances[step],cfg)
                errors.append(np.linalg.norm(state[:2]-target));interventions.append(1.0-alpha);energy.append(np.dot(control,control));margins.append(safety_margin(state,cfg))
            rows.append({
                "method":method,"episode":episode,
                "tracking_rmse":float(np.sqrt(np.mean(np.square(errors)))),
                "intervention":float(np.mean(interventions)),
                "control_energy":float(cfg.dt*np.sum(energy)),
                "minimum_margin":float(np.min(margins)),
                "violations":int(np.sum(np.asarray(margins)<-1e-10)),
                "retained_steps":retained_steps,"evaluations":float(np.mean(evaluations)),
            })
        selected=[r for r in rows if r["method"]==method]
        print(
            f"method={method:20s} rmse={np.mean([r['tracking_rmse'] for r in selected]):.5f} "
            f"intervention={np.mean([r['intervention'] for r in selected]):.5f} "
            f"energy={np.mean([r['control_energy'] for r in selected]):.4f} "
            f"min_margin={min(r['minimum_margin'] for r in selected):.5f} "
            f"violations={sum(r['violations'] for r in selected)} retained={sum(r['retained_steps'] for r in selected)} "
            f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f}"
        )
    proposed={r["episode"]:r for r in rows if r["method"]=="proposed_transport"}
    for baseline in METHODS[:-1]:
        reference_rows={r["episode"]:r for r in rows if r["method"]==baseline}
        for metric in ("tracking_rmse","intervention"):
            difference=np.array([proposed[i][metric]-reference_rows[i][metric] for i in sorted(proposed)])
            nonzero=difference[np.abs(difference)>1e-14];p=1.0 if nonzero.size==0 else wilcoxon(nonzero).pvalue
            print(f"vs={baseline:20s} metric={metric:14s} delta={difference.mean():+.6f} better={np.sum(difference<0)}/24 p={p:.3e}")
    output=ROOT/"results"/"planar_tracking";output.mkdir(parents=True,exist_ok=True)
    with (output/"episode_results.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(key for row in rows for key in row)));writer.writeheader();writer.writerows(rows)


if __name__=="__main__":main()
