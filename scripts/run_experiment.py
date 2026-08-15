import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd



def run_one(root, outdir, name, kind, args):
    env = os.environ.copy()
    src = str(root / 'src')
    env['PYTHONPATH'] = src + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['OMP_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    cmd = [sys.executable, str(root / 'scripts' / '_train_one.py'),
           '--kind', kind, '--name', name,
           '--steps', str(args.steps), '--n-per-cluster', str(args.n_per_cluster),
           '--batch-size', str(args.batch_size), '--seed', str(args.seed),
           '--eval-pairs', str(args.eval_pairs), '--outdir', str(outdir)]
    print('training', name, flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--n-per-cluster', type=int, default=500)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--eval-pairs', type=int, default=10000)
    p.add_argument('--outdir', type=Path, default=Path('outputs'))
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    args.outdir.mkdir(parents=True, exist_ok=True)
    arrays = None
    rows, cp_frames = [], []

    for name, kind in [('linear','linear'), ('additive_mlp','additive_mlp'), ('black_box','black_box')]:
        run_one(root, args.outdir, name, kind, args)
        final = json.loads((args.outdir / f'{name}_final.json').read_text())
        final.pop('train minibatch FM MSE', None); final.pop('step', None); final.pop('model parameters', None)
        rows.append({'model': name, **final})
        c = pd.read_csv(args.outdir / f'{name}_checkpoints.csv'); c.insert(0, 'model', name); cp_frames.append(c)
        z = np.load(args.outdir / f'{name}_run.npz')
        if arrays is None:
            arrays = {'Y': z['Y'], 'labels': z['labels']}
        arrays[f'x_{name}'] = z['x']; arrays[f'history_{name}'] = z['history']
        if name == 'additive_mlp':
            arrays['additive_grid'] = z['additive_grid']; arrays['additive_curve'] = z['additive_curve']

    df = pd.DataFrame(rows).set_index('model')
    cp_df = pd.concat(cp_frames, ignore_index=True)
    df.to_csv(args.outdir / 'demo_metrics.csv')
    cp_df.to_csv(args.outdir / 'demo_checkpoint_metrics.csv', index=False)
    (args.outdir / 'demo_metrics.json').write_text(json.dumps(df.to_dict(orient='index'), indent=2))
    np.savez(args.outdir / 'demo_arrays.npz', **arrays)
    for name in ['linear','additive_mlp','black_box']:
        for suffix in ['_run.npz','_final.json','_checkpoints.csv']:
            (args.outdir / f'{name}{suffix}').unlink(missing_ok=True)
    print(df.round(4).to_string(), flush=True)
    print('saved to', args.outdir.resolve(), flush=True)


if __name__ == '__main__':
    main()
