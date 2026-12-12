"""Terminal-certified interruption tests and end-to-end timing comparisons."""
from pathlib import Path
import csv
import json
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from anytime_reachability import (ReachabilityConfig, BACKUP_P, BACKUP_RADIUS,
    anytime_joint_filter, nominal_and_fallback_sequences)
from plant_utils import step_plant, safety_margin

OUT = ROOT / 'results' / 'interruption_and_timing'
K = np.array([2.169231222772, 1.381007738310])

def terminal_margin(x):
    return min(BACKUP_RADIUS**2 - x[[a, a+2]] @ BACKUP_P @ x[[a, a+2]] for a in (0, 1))

class CertifiedPolicy:
    """Certified open-loop prefix followed by the invariant-set feedback law.

    The initial measured state must be in the certified backup set. A failed
    candidate calculation never replaces the retained policy. Measurements in
    these experiments are exact; each new certification includes its own box.
    """
    def __init__(self, initial):
        if terminal_margin(initial) < 0:
            raise ValueError('Initial state is outside the certified backup set')
        self.prefix = np.empty((0, 2))

    def step(self, x, target, budget, cfg, strategy):
        result = dict(selected_alpha=0., evaluations=0)
        if budget:
            result = anytime_joint_filter(x, target, strategy, budget, cfg, require_terminal=True)
            if result['selected_alpha'] > 0:
                nominal, backup = nominal_and_fallback_sequences(x, target, cfg)
                a = result['selected_alpha']
                self.prefix = a*nominal+(1-a)*backup
        if len(self.prefix):
            u = self.prefix[0].copy()
            self.prefix = self.prefix[1:].copy()
            feedback = False
        else:
            if terminal_margin(x) < -1e-9:
                raise AssertionError('Feedback entered outside its invariant set')
            u = -K[0]*x[:2]-K[1]*x[2:]
            feedback = True
        if np.max(np.abs(u)) > cfg.control_limit+1e-9:
            raise AssertionError('Input constraint violated')
        return u, result, feedback

def save_csv(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row))); w.writeheader(); w.writerows(rows)

def interruption():
    cfg = ReachabilityConfig(); rng = np.random.default_rng(20261106)
    scenarios=[]
    for e in range(24):
        x=np.r_[rng.uniform(-.45,.45,2),rng.uniform(-.18,.18,2)]
        p=rng.uniform(cfg.parameter_lower,cfg.parameter_upper)
        w=rng.uniform(-cfg.disturbance,cfg.disturbance,(96,2))
        phase=rng.uniform(-np.pi,np.pi)
        budgets=rng.choice([0,8,16,32],96,p=[.15,.2,.3,.35]); budgets[24:60]=0
        targets=np.array([.88*np.sin(np.array([.55,.72])*k*cfg.dt+phase) for k in range(96)])
        scenarios.append((x,p,w,targets,budgets))
    rows=[]; traces={}
    for strategy in ['constraint_directed','global_transport','certificate_transport']:
        for e,(initial,p,w,targets,budgets) in enumerate(scenarios):
            x=initial.copy(); policy=CertifiedPolicy(x); errors=[]; deviations=[]; margins=[]; feedbacks=0; updates=0; traj=[x.copy()]; controls=[]
            for k,budget in enumerate(budgets):
                nominal,_=nominal_and_fallback_sequences(x,targets[k],cfg)
                u,r,feedback=policy.step(x,targets[k],int(budget),cfg,strategy)
                deviations.append(float(np.linalg.norm(u-nominal[0])))
                x=step_plant(x,u,p,w[k],cfg); traj.append(x.copy()); controls.append(u)
                margins.append(safety_margin(x,cfg)); errors.append(np.sum((x[:2]-targets[k])**2))
                feedbacks+=int(feedback); updates+=int(r['selected_alpha']>0)
            rows.append(dict(strategy=strategy,episode=e,rmse=np.sqrt(np.mean(errors)),
                input_deviation=np.mean(deviations),minimum_margin=min(margins),
                violations=sum(v < -1e-9 for v in margins),feedback_steps=feedbacks,certified_updates=updates))
            if e==0:
                traces[strategy+'_x']=np.array(traj);traces[strategy+'_u']=np.array(controls)
        print(strategy, {key:float(np.mean([r[key] for r in rows if r['strategy']==strategy])) for key in ['rmse','input_deviation','violations','feedback_steps']},flush=True)
    traces.update(dt=cfg.dt,targets=scenarios[0][3],budgets=scenarios[0][4])
    np.savez_compressed(OUT/'interruption.npz',**traces); save_csv('interruption.csv',rows)

def timing():
    cfg=ReachabilityConfig();rng=np.random.default_rng(417)
    queries=[(np.r_[rng.uniform(-.65,.65,2),rng.uniform(-.3,.3,2)],rng.uniform(-.9,.9,2)) for _ in range(80)]
    strategies=['constraint_directed','global_transport','certificate_transport'];rows=[]
    for _ in range(3):
        for s in strategies:anytime_joint_filter(*queries[0],s,32,cfg,require_terminal=True)
    for q,(x,target) in enumerate(queries):
        for regime,limit,budget in [('count',None,32),('10ms',.01,10000),('30ms',.03,10000),('60ms',.06,10000)]:
            for s in rng.permutation(strategies):
                start=perf_counter();r=anytime_joint_filter(x,target,s,budget,cfg,require_terminal=True,time_limit=limit);elapsed=perf_counter()-start
                rows.append(dict(query=q,strategy=s,regime=regime,wall_seconds=elapsed,
                    sensitivity_seconds=r['sensitivity_seconds'],intervention=r['intervention'],evaluations=r['evaluations']))
    save_csv('timing.csv',rows)
    summary=[]
    for regime in ['count','10ms','30ms','60ms']:
        for s in strategies:
            sub=[r for r in rows if r['strategy']==s and r['regime']==regime];t=[r['wall_seconds']*1000 for r in sub]
            summary.append(dict(regime=regime,strategy=s,median_ms=np.median(t),p95_ms=np.quantile(t,.95),max_ms=max(t),
                mean_intervention=np.mean([r['intervention'] for r in sub]),mean_sensitivity_ms=np.mean([r['sensitivity_seconds']*1000 for r in sub])))
    (OUT/'timing_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    interruption();timing()
