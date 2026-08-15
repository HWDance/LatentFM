import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd



def run_one(root, outdir, name, kind, args, bottleneck_dim=None, no_cluster=False):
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
    if bottleneck_dim is not None:
        cmd += ['--bottleneck-dim', str(bottleneck_dim)]
    if no_cluster:
        cmd += ['--no-cluster-metrics']
    print('training', name, flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--n-per-cluster', type=int, default=500)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--eval-pairs', type=int, default=10000)
    p.add_argument('--outdir', type=Path, default=Path('outputs/bottleneck_sweep'))
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    args.outdir.mkdir(parents=True, exist_ok=True)
    arrays = None
    rows, cp_frames = [], []

    for r in [1,2,4,8,16]:
        name = f'film_r{r}'
        run_one(root, args.outdir, name, 'film', args, bottleneck_dim=r)
        final = json.loads((args.outdir / f'{name}_final.json').read_text())
        params = final.pop('model parameters'); final.pop('train minibatch FM MSE', None); final.pop('step', None)
        rows.append({'model': name, 'bottleneck_dim': r, **final, 'model parameters': params})
        c = pd.read_csv(args.outdir / f'{name}_checkpoints.csv'); c.insert(0, 'model', name); cp_frames.append(c)
        z = np.load(args.outdir / f'{name}_run.npz')
        if arrays is None:
            arrays = {'Y': z['Y'], 'labels': z['labels']}
        arrays[f'x_{name}'] = z['x']; arrays[f'history_{name}'] = z['history']
        arrays[f'code_grid_{name}'] = z['code_grid']; arrays[f'code_{name}'] = z['code']

    run_one(root, args.outdir, 'no_latent', 'no_latent', args, no_cluster=True)
    final = json.loads((args.outdir / 'no_latent_final.json').read_text())
    params = final.pop('model parameters'); final.pop('train minibatch FM MSE', None); final.pop('step', None)
    base = final['FM MSE']
    rows.append({'model':'no_latent','bottleneck_dim':np.nan,'FM MSE':base,
                 'permuted-x MSE':base,'x-use ratio':1.0,
                 'ARI (5-means on x)':np.nan,'NMI':np.nan,'cluster accuracy':np.nan,
                 'petal R2':np.nan,'true-petal silhouette':np.nan,'min gap / pooled SD':np.nan,
                 '5-means silhouette':np.nan,'model parameters':params})
    c = pd.read_csv(args.outdir / 'no_latent_checkpoints.csv'); c.insert(0,'model','no_latent'); cp_frames.append(c)
    z = np.load(args.outdir / 'no_latent_run.npz'); arrays['history_no_latent'] = z['history']

    df = pd.DataFrame(rows).set_index('model')
    cp_df = pd.concat(cp_frames, ignore_index=True, sort=False)
    df.to_csv(args.outdir / 'bottleneck_metrics.csv')
    cp_df.to_csv(args.outdir / 'bottleneck_checkpoint_metrics.csv', index=False)
    (args.outdir / 'bottleneck_metrics.json').write_text(json.dumps(df.to_dict(orient='index'), indent=2))
    np.savez(args.outdir / 'bottleneck_arrays.npz', **arrays)

    for name in [f'film_r{r}' for r in [1,2,4,8,16]] + ['no_latent']:
        for suffix in ['_run.npz','_final.json','_checkpoints.csv']:
            (args.outdir / f'{name}{suffix}').unlink(missing_ok=True)
    print(df.round(4).to_string(), flush=True)
    print('saved to', args.outdir.resolve(), flush=True)


if __name__ == '__main__':
    main()
