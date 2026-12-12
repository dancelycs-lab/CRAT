# CRAT: Reproduction Code

Code and data for **Anytime Robust Safety Filtering for Nonlinear Systems via Reachability Certificate Transport**.

## Installation

Use Python 3.11. Run the following commands from this directory:

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Generate the nine numerical result figures from the supplied data:

```bash
python reproduce.py figures
```

The PDF figures are saved in `figures/`.

Rerun the experiments, regenerate the figures with recomputed trajectories, and check the certificate conditions:

```bash
python reproduce.py experiments
python reproduce.py figures --fresh
python reproduce.py checks
```

These commands overwrite the supplied results in `results/`. Execution times depend on the hardware. No GPU or graphical desktop is required.

## Independent Reachability Verification

The separate Ariadne verification requires Ariadne 2.5.3 and its `pyariadne` bindings to be available in the Python environment:

```bash
python reproduce.py ariadne
```

Ariadne is not required to regenerate the figures from the supplied data.
