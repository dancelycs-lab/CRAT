"""Full control-sequence predictive filtering versus one-dimensional transport.

Implements the finite-horizon minimum first-input correction formulation of
Wabersich and Zeilinger (Automatica, 2021), using this study's robust interval
constraints and terminal ellipsoid. This is not author-provided software.
"""
from pathlib import Path
import sys
import csv
from time import perf_counter
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from anytime_reachability import (ReachabilityConfig,ParameterBox,evaluate_box,
    anytime_joint_filter,nominal_and_fallback_sequences)

def main():
    cfg=ReachabilityConfig();rng=np.random.default_rng(20261108)
    box=ParameterBox(np.array(cfg.parameter_lower),np.array(cfg.parameter_upper))
    rows=[];queries=[]
    while len(queries)<24:
        x=np.r_[rng.uniform(-.68,.68,2),rng.uniform(-.32,.32,2)];target=rng.uniform(-.92,.92,2)
        nominal,backup=nominal_and_fallback_sequences(x,target,cfg)
        e=evaluate_box(x,backup,box,cfg)
        if min(e.lower_margin,min(e.terminal_axis_margins))>=0:
            queries.append((x,target,nominal,backup))
    for q,(x,target,nominal,backup) in enumerate(queries):
        start=perf_counter();r=anytime_joint_filter(x,target,'certificate_transport',32,cfg,require_terminal=True)
        u=r['selected_alpha']*nominal+(1-r['selected_alpha'])*backup
        rows.append(dict(query=q,method='CRAT',input_deviation=np.linalg.norm(u[0]-nominal[0]),
            elapsed_ms=1000*(perf_counter()-start),solver_success=1,feasible=1))
        start=perf_counter();best=backup.copy();best_value=np.sum((backup[0]-nominal[0])**2)
        def objective(flat):return float(np.sum((flat[:2]-nominal[0])**2))
        def constraints(flat):
            nonlocal best,best_value
            controls=flat.reshape(cfg.horizon,2); e=evaluate_box(x,controls,box,cfg)
            margins=np.r_[e.stage_margins.ravel(),e.terminal_axis_margins]
            value=objective(flat)
            if np.min(margins)>=0 and value<best_value:
                best=controls.copy();best_value=value
            return margins
        solution=minimize(objective,backup.ravel(),method='SLSQP',bounds=[(-cfg.control_limit,cfg.control_limit)]*(2*cfg.horizon),
            constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=100,ftol=1e-8))
        constraints(solution.x)
        e=evaluate_box(x,best,box,cfg)
        rows.append(dict(query=q,method='Sequence-PSF',input_deviation=np.linalg.norm(best[0]-nominal[0]),
            elapsed_ms=1000*(perf_counter()-start),solver_success=int(solution.success),
            feasible=int(min(e.lower_margin,min(e.terminal_axis_margins))>=0)))
        print(q,rows[-2:],flush=True)
    out=ROOT/'results/interruption_and_timing/sequence_psf.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in rows for key in row)));w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
