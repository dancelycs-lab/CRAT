"""Falsification test for the analytically certified planar backup set."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT/"results"/"capture_set"/"certificate.csv").open("r",encoding="utf-8") as handle:
        row=next(csv.DictReader(handle))
    kp=float(row["kp"]);kv=float(row["kv"]);radius=float(row["certified_capture_radius"])
    p=np.array([[float(row["p11"]),float(row["p12"])],[float(row["p12"]),float(row["p22"])]] )
    rng=np.random.default_rng(20261123)
    count=200_000;violations=0;minimum_set_margin=np.inf;minimum_state_margin=np.inf;minimum_input_margin=np.inf
    chol=np.linalg.cholesky(p)
    for _ in range(count):
        direction=rng.normal(size=2);direction/=np.linalg.norm(direction)
        radial=radius*np.sqrt(rng.uniform())
        state=np.linalg.solve(chol.T,radial*direction)
        gain=rng.uniform(0.72,1.25);drag=rng.uniform(0.08,0.40);nonlinear=rng.uniform(0.12,0.42);disturbance=rng.uniform(-0.012,0.012)
        control=-kp*state[0]-kv*state[1]
        next_state=np.array([
            state[0]+0.08*state[1],
            state[1]+0.08*(gain*control-drag*state[1]+nonlinear*state[0]**3+disturbance),
        ])
        set_margin=radius**2-next_state@p@next_state
        state_margin=min(1.0-abs(next_state[0]),1.55-abs(next_state[1]))
        input_margin=2.2-abs(control)
        minimum_set_margin=min(minimum_set_margin,set_margin)
        minimum_state_margin=min(minimum_state_margin,state_margin)
        minimum_input_margin=min(minimum_input_margin,input_margin)
        violations+=int(min(set_margin,state_margin,input_margin)<-1e-10)
    print(f"samples={count} violations={violations}")
    print(f"minimum_set_margin={minimum_set_margin:.9e}")
    print(f"minimum_state_margin={minimum_state_margin:.9e}")
    print(f"minimum_input_margin={minimum_input_margin:.9e}")
    if violations:
        raise AssertionError("Capture-set falsification test failed")
    print("Result: PASS")


if __name__=="__main__":
    main()
