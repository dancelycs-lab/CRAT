"""Numerically challenge the trajectory-margin Lipschitz bounds."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from anytime_reachability import ReachabilityConfig, blend_safety_lipschitz, nominal_and_fallback_sequences  # noqa: E402
from joint_servo_reachability import ServoConfig, _transport_lipschitz, sequences  # noqa: E402
from test_certificate_transport import sampled_margin  # noqa: E402
from test_servo_transport import simulate_margin  # noqa: E402


def audit_planar():
    cfg=ReachabilityConfig(); rng=np.random.default_rng(20261115)
    minimum_slack=np.inf; count=0
    for _ in range(100):
        center=np.concatenate((rng.uniform(-0.78,0.78,2),rng.uniform(-0.40,0.40,2)))
        target=rng.uniform(-0.90,0.90,2)
        nominal,fallback=nominal_and_fallback_sequences(center,target,cfg)
        bound=blend_safety_lipschitz(center,nominal,fallback,cfg)
        for _ in range(50):
            alpha1,alpha2=rng.uniform(size=2)
            initial=center+rng.uniform(-cfg.initial_radius,cfg.initial_radius,4)
            parameters=rng.uniform(np.asarray(cfg.parameter_lower),np.asarray(cfg.parameter_upper))
            disturbances=rng.uniform(-cfg.disturbance,cfg.disturbance,(cfg.horizon,2))
            margin1=sampled_margin(initial,alpha1*nominal+(1-alpha1)*fallback,parameters,disturbances,cfg)
            margin2=sampled_margin(initial,alpha2*nominal+(1-alpha2)*fallback,parameters,disturbances,cfg)
            slack=bound*abs(alpha1-alpha2)-abs(margin1-margin2)
            if slack < -1e-10:
                raise AssertionError(f"Planar Lipschitz bound failed: {slack}")
            minimum_slack=min(minimum_slack,slack);count+=1
    print(f"Planar pairs={count}, minimum bound slack={minimum_slack:.6e}")


def audit_servo():
    cfg=ServoConfig();rng=np.random.default_rng(20261116)
    minimum_slack=np.inf;count=0
    for _ in range(80):
        center=np.concatenate((rng.uniform(-0.60,0.60,cfg.axes),rng.uniform(-0.26,0.26,cfg.axes)))
        target=rng.uniform(-0.88,0.88,cfg.axes)
        nominal,fallback,_=sequences(center,target,cfg)
        bound=_transport_lipschitz(center,nominal,fallback,cfg)
        for _ in range(50):
            alpha1,alpha2=rng.uniform(size=2)
            initial=center+rng.uniform(-cfg.initial_radius,cfg.initial_radius,2*cfg.axes)
            parameters=rng.uniform(np.asarray(cfg.parameter_lower),np.asarray(cfg.parameter_upper))
            disturbances=rng.uniform(-cfg.disturbance,cfg.disturbance,(cfg.horizon,cfg.axes))
            margin1=simulate_margin(initial,alpha1*nominal+(1-alpha1)*fallback,parameters,disturbances,cfg)
            margin2=simulate_margin(initial,alpha2*nominal+(1-alpha2)*fallback,parameters,disturbances,cfg)
            slack=bound*abs(alpha1-alpha2)-abs(margin1-margin2)
            if slack < -1e-10:
                raise AssertionError(f"Servo Lipschitz bound failed: {slack}")
            minimum_slack=min(minimum_slack,slack);count+=1
    print(f"Servo pairs={count}, minimum bound slack={minimum_slack:.6e}")


def main():
    audit_planar();audit_servo();print("Result: PASS")


if __name__=="__main__":
    main()
