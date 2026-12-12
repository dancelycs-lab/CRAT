"""Multi-seed robustness of terminal-constrained certificate transport."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from anytime_reachability import ReachabilityConfig,anytime_joint_filter,fixed_precision_filter  # noqa: E402


def main():
    cfg=ReachabilityConfig();pooled={name:[] for name in ("constraint","global","fixed","transport")};rows=[]
    for seed in range(10):
        rng=np.random.default_rng(20261200+seed);values={name:[] for name in pooled}
        for query in range(100):
            state=np.concatenate((rng.uniform(-0.78,0.78,2),rng.uniform(-0.40,0.40,2)))
            target=rng.uniform(-0.92,0.92,2)
            results={
                "constraint":anytime_joint_filter(state,target,"constraint_directed",32,cfg,require_terminal=True),
                "global":anytime_joint_filter(state,target,"global_transport",32,cfg,require_terminal=True),
                "fixed":fixed_precision_filter(state,target,64,cfg,require_terminal=True),
                "transport":anytime_joint_filter(state,target,"certificate_transport",32,cfg,require_terminal=True),
            }
            for name,result in results.items():
                values[name].append(result["intervention"]);pooled[name].append(result["intervention"])
                rows.append({
                    "seed":seed,"query":query,"method":name,
                    "intervention":result["intervention"],
                    "fallback":result["fallback"],"evaluations":result["evaluations"],
                })
        print("seed",seed," ".join(f"{name}={np.mean(values[name]):.5f}" for name in values))
    proposed=np.asarray(pooled["transport"])
    for baseline in ("constraint","global","fixed"):
        reference=np.asarray(pooled[baseline]);difference=proposed-reference
        nonzero=difference[np.abs(difference)>1e-14]
        pvalue=1.0 if nonzero.size==0 else wilcoxon(nonzero).pvalue
        print(
            f"vs={baseline:10s} delta={difference.mean():+.6f} "
            f"better={np.sum(difference<-1e-12)} equal={np.sum(np.abs(difference)<=1e-12)} "
            f"worse={np.sum(difference>1e-12)} p={pvalue:.3e}"
        )
    output=ROOT/"results"/"repeated_queries";output.mkdir(parents=True,exist_ok=True)
    with (output/"query_results.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(key for row in rows for key in row)));writer.writeheader();writer.writerows(rows)


if __name__=="__main__":main()
