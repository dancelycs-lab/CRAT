"""Reproduce the manuscript results from a single entry point."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ['path_certification', 'terminal_certification', 'repeated_queries',
 'planar_tracking', 'boundary_tracking', 'servo_certification', 'servo_tracking',
 'pendulum_comparison', 'budget_comparison', 'uncertainty_comparison',
 'interruption_and_timing', 'sequence_optimization']
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['figures', 'experiments', 'checks', 'smoke', 'ariadne'])
    parser.add_argument('--fresh', action='store_true', help='Recompute plotted response trajectories.')
    args = parser.parse_args()
    if args.fresh and args.mode != 'figures': parser.error('--fresh requires figures')
    if args.fresh:
        for name in ['planar', 'boundary', 'servo', 'pendulum']:
            (ROOT / 'results/control_responses' / (name + '.npz')).unlink(missing_ok=True)
    jobs = {'figures': [ROOT/'plotting/plot_results.py'],
            'experiments': [ROOT/'experiments'/(x+'.py') for x in EXPERIMENTS],
            'checks': sorted((ROOT/'validation').glob('test_*.py')),
            'smoke': [ROOT/'validation/test_capture_set.py', ROOT/'experiments/terminal_certification.py'],
            'ariadne': [ROOT/'experiments/ariadne_verification.py']}[args.mode]
    env = dict(os.environ, MPLBACKEND='Agg')
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT/x) for x in ['src','experiments','plotting','validation']) + os.pathsep + env.get('PYTHONPATH','')
    for job in jobs:
        print('Running ' + job.stem, flush=True)
        command = [sys.executable, str(job)]
        if args.mode == 'ariadne': command += ['--queries', '200']
        subprocess.run(command, cwd=ROOT, env=env, check=True)
if __name__ == '__main__': main()
