"""Generate manuscript figures from the recorded Paper4 experiments."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from anytime_reachability import (  # noqa: E402
    ReachabilityConfig,
    nominal_and_fallback_sequences,
)
from boundary_tracking import scenarios  # noqa: E402
from plant_utils import safety_margin, step_plant  # noqa: E402
from planar_tracking import (  # noqa: E402
    BACKUP_KP,
    BACKUP_KV,
    filter_result,
)


METHODS = (
    "asv_uniform",
    "ara_error",
    "cdra_constraint",
    "fagil_global_lipschitz",
    "fixed_precision_psf",
    "proposed_transport",
)
LABELS = {
    "asv_uniform": "ASV-Uniform",
    "ara_error": "ARA-Error",
    "cdra_constraint": "CDRA-Constraint",
    "fagil_global_lipschitz": "FAGIL-Global",
    "fixed_precision_psf": "Fixed-Precision PSF",
    "proposed_transport": "CRAT (proposed)",
    "unfiltered_nominal": "Nominal",
    "backup_only": "Backup only",
}
COLORS = {
    "asv_uniform": "#7f7f7f",
    "ara_error": "#8c6bb1",
    "cdra_constraint": "#d95f02",
    "fagil_global_lipschitz": "#1b9e77",
    "fixed_precision_psf": "#7570b3",
    "proposed_transport": "#2166ac",
    "unfiltered_nominal": "#b2182b",
    "backup_only": "#4d4d4d",
}


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def setup_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.4,
            "legend.fontsize": 7.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.25,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax, label):
    ax.text(
        0.018,
        0.955,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.7},
        zorder=20,
    )


def finish(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)


def grouped_metric(rows, group_keys, metric):
    values = defaultdict(list)
    for row in rows:
        key = tuple(row[item] for item in group_keys)
        values[key].append(float(row[metric]))
    return {key: float(np.mean(data)) for key, data in values.items()}


def main():
    setup_style()
    figure_certificate_profiles()
    figure_validation_profiles()
    figure_budget_profiles()
    from plot_responses import main as control_figures
    control_figures()
    print(f"Generated manuscript figures in {FIGURES}")


def figure_certificate_profiles():
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.7),layout='constrained')
    styles=['--',':','-.',(0,(5,2,1,2)),(0,(2,2)),'-']
    for column,folder in enumerate(['path_certification','terminal_certification']):
        rows=read_rows(RESULTS/folder/'query_results.csv')
        for j,m in enumerate(METHODS):
            selected=sorted([r for r in rows if r['method']==m],key=lambda r:int(r['query']))
            y=np.array([float(r['intervention']) for r in selected]); x=np.arange(1,len(y)+1)
            axes[0,column].plot(x,np.cumsum(y)/x,color=COLORS[m],ls=styles[j],label=LABELS[m])
            y=np.array([float(r['evaluations']) for r in selected])
            axes[1,column].plot(x,np.cumsum(y),color=COLORS[m],ls=styles[j])
        axes[0,column].set_ylabel('Cumulative mean intervention')
        axes[1,column].set_ylabel('Cumulative propagations')
        for row in range(2):
            axes[row,column].set_xlabel('Query index');axes[row,column].grid(alpha=.18)
        axes[0,column].set_title(['Finite-horizon certification','Path and terminal certification'][column])
    lo,hi=axes[0,0].get_ylim();axes[0,0].set_ylim(lo,hi+(hi-lo)*.9)
    axes[0,0].legend(loc='upper right',ncol=2,fontsize=6.8)
    finish(fig,'Fig2_mechanism.pdf')


def figure_validation_profiles():
    rows=read_rows(RESULTS/'ariadne_verification'/'query_results.csv')
    fixed=np.array([1-float(r['recursive_fixed_alpha']) for r in rows])
    prop=np.array([1-float(r['recursive_transported_alpha']) for r in rows])
    x=np.arange(1,len(rows)+1)
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.5),layout='constrained')
    axes[0,0].plot(x,np.cumsum(fixed)/x,'--',label='Fixed-grid certificate')
    axes[0,0].plot(x,np.cumsum(prop)/x,label='Transported certificate')
    axes[0,0].set_ylabel('Cumulative mean intervention');axes[0,0].legend(loc='upper right')
    axes[0,1].plot(x,np.cumsum(fixed-prop),color=COLORS['proposed_transport'])
    axes[0,1].set_ylabel('Cumulative intervention reduction')
    for ax,key,label in [(axes[1,0],'recursive_ariadne_margin','Verified path margin'),(axes[1,1],'recursive_capture_margin','Verified terminal margin')]:
        ax.plot(x,[float(r[key]) for r in rows],lw=.9)
        ax.axhline(0,color='k',ls='--',lw=.8,label='Admissibility boundary')
        ax.set_ylabel(label);ax.legend(loc='upper right',fontsize=6.8)
    for ax in axes.flat:ax.set_xlabel('Query index');ax.grid(alpha=.18)
    finish(fig,'Fig5_ariadne.pdf')


def figure_budget_profiles():
    rows=read_rows(RESULTS/'budget_comparison'/'query_results.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.5),layout='constrained')
    strategies=['sequential_objective','portfolio_uniform','constraint_directed','certificate_transport']
    labels=['Sequential objective','Uniform portfolio','Constraint-directed','CRAT (proposed)']
    for metric,ax,label in zip(['intervention','evaluations'],axes,['Mean intervention','Mean propagations used']):
        means=grouped_metric(rows,('strategy','budget'),metric)
        for st,name,style,color in zip(strategies,labels,[':', '--','-.','-'],[COLORS['ara_error'],COLORS['asv_uniform'],COLORS['cdra_constraint'],COLORS['proposed_transport']]):
            budgets=sorted({int(r['budget']) for r in rows if r['strategy']==st})
            ax.plot(budgets,[means[(st,str(b))] for b in budgets],ls=style,marker='o',ms=3,label=name,color=color)
        ax.set_xscale('log',base=2);ax.set_xlabel('Available propagation budget');ax.set_ylabel(label);ax.grid(alpha=.18)
        lo,hi=ax.get_ylim();ax.set_ylim(lo,hi+.7*(hi-lo));ax.legend(loc='upper center',ncol=2,fontsize=6.7)
    finish(fig,'Fig6_anytime_robustness.pdf')


if __name__ == "__main__":
    main()
