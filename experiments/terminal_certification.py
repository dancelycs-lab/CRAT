"""Matched-budget public-baseline adaptations with terminal capture enforced."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,anytime_filter,anytime_joint_filter,candidate_sequences,
    certify_candidate,fixed_precision_filter,
)


def main():
    cfg=ReachabilityConfig();rng=np.random.default_rng(20261124)
    queries=[(
        np.concatenate((rng.uniform(-0.78,0.78,2),rng.uniform(-0.40,0.40,2))),
        rng.uniform(-0.92,0.92,2),
    ) for _ in range(200)]
    methods=("asv_uniform","ara_error","cdra_constraint","fagil_global_lipschitz","fixed_precision_psf","proposed_transport")
    rows=[];fallback_certificates=0
    for query,(state,target) in enumerate(queries):
        _,fallback=candidate_sequences(state,target,cfg)[-1]
        result=certify_candidate(state,fallback,"objective",256,cfg,require_terminal=True)
        fallback_certificates+=int(result.status=="safe")
    print(f"retained_fallback_terminal_certificates={fallback_certificates}/200")
    if fallback_certificates<200:
        raise SystemExit("The sampled operating region is not covered by the retained recursive fallback.")
    for method in methods:
        for query,(state,target) in enumerate(queries):
            if method=="asv_uniform":
                result=anytime_filter(state,target,"uniform",32,cfg,require_terminal=True)
            elif method=="ara_error":
                result=anytime_filter(state,target,"error",32,cfg,require_terminal=True)
            elif method=="cdra_constraint":
                result=anytime_joint_filter(state,target,"constraint_directed",32,cfg,require_terminal=True)
            elif method=="fagil_global_lipschitz":
                result=anytime_joint_filter(state,target,"global_transport",32,cfg,require_terminal=True)
            elif method=="fixed_precision_psf":
                result=fixed_precision_filter(state,target,64,cfg,require_terminal=True)
            else:
                result=anytime_joint_filter(state,target,"certificate_transport",32,cfg,require_terminal=True)
            result.update({"method":method,"query":query});rows.append(result)
        selected=[row for row in rows if row["method"]==method]
        print(
            f"method={method:20s} intervention={np.mean([r['intervention'] for r in selected]):.5f} "
            f"fallback={sum(r['fallback'] for r in selected):3d}/200 "
            f"evaluations={np.mean([r['evaluations'] for r in selected]):.2f}"
        )
    output=ROOT/"results"/"terminal_certification";output.mkdir(parents=True,exist_ok=True)
    with (output/"query_results.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(key for row in rows for key in row)));writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
