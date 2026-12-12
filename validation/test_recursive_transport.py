"""Falsify safety and terminal capture of recursive transported continuations."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from anytime_reachability import (  # noqa: E402
    BACKUP_P,BACKUP_RADIUS,ReachabilityConfig,anytime_joint_filter,
    candidate_sequences,certify_candidate,nominal_and_fallback_sequences,
)


def rollout(initial,controls,parameters,disturbances,cfg):
    state=initial.copy();margin=min(cfg.position_limit-np.max(np.abs(state[:2])),cfg.velocity_limit-np.max(np.abs(state[2:])))
    gx,gy,dx,dy,nonlinear=parameters
    for control,disturbance in zip(controls,disturbances):
        p=state[:2].copy();v=state[2:].copy()
        acceleration=np.array([gx*control[0]-dx*v[0]+nonlinear*p[0]**3,gy*control[1]-dy*v[1]+nonlinear*p[1]**3])+disturbance
        state[:2]=p+cfg.dt*v;state[2:]=v+cfg.dt*acceleration
        margin=min(margin,cfg.position_limit-np.max(np.abs(state[:2])),cfg.velocity_limit-np.max(np.abs(state[2:])))
    capture=min(BACKUP_RADIUS**2-np.array([state[a],state[2+a]])@BACKUP_P@np.array([state[a],state[2+a]]) for a in range(2))
    return margin,float(capture)


def main():
    cfg=ReachabilityConfig();query_rng=np.random.default_rng(20261126);sample_rng=np.random.default_rng(20261127)
    count=0;safety_violations=0;capture_violations=0;minimum_safety=np.inf;minimum_capture=np.inf
    for _ in range(160):
        state=np.concatenate((query_rng.uniform(-0.78,0.78,2),query_rng.uniform(-0.40,0.40,2)));target=query_rng.uniform(-0.92,0.92,2)
        result=anytime_joint_filter(state,target,"certificate_transport",32,cfg,require_terminal=True);alpha=result["selected_alpha"]
        nominal,fallback=nominal_and_fallback_sequences(state,target,cfg);controls=alpha*nominal+(1-alpha)*fallback
        if alpha==0.0:
            outcome=certify_candidate(state,controls,"objective",256,cfg,require_terminal=True)
            if outcome.status!="safe":raise AssertionError("Uncertified recursive fallback")
        for _ in range(100):
            initial=state+sample_rng.uniform(-cfg.initial_radius,cfg.initial_radius,4)
            parameters=sample_rng.uniform(cfg.parameter_lower,cfg.parameter_upper)
            disturbances=sample_rng.uniform(-cfg.disturbance,cfg.disturbance,(cfg.horizon,2))
            safety,capture=rollout(initial,controls,parameters,disturbances,cfg)
            minimum_safety=min(minimum_safety,safety);minimum_capture=min(minimum_capture,capture)
            safety_violations+=int(safety<-1e-10);capture_violations+=int(capture<-1e-10);count+=1
    print(f"samples={count} safety_violations={safety_violations} capture_violations={capture_violations}")
    print(f"minimum_safety_margin={minimum_safety:.9e} minimum_capture_margin={minimum_capture:.9e}")
    if safety_violations or capture_violations:raise AssertionError("Recursive transport falsification failed")
    print("Result: PASS")


if __name__=="__main__":main()
