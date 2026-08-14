import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from latent_transport_fm import (
    make_five_petals, TrainConfig, train_model, fm_mse,
    latent_clustering_metrics,
)


def n_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--n-per-cluster', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--outdir', type=Path, default=Path('outputs/bottleneck_sweep'))
    args = p.parse_args()

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    args.outdir.mkdir(parents=True, exist_ok=True)

    y, labels = make_five_petals(n_per_cluster=args.n_per_cluster, seed=0)
    labels_np = labels.cpu().numpy()
    arrays = {'Y': y.cpu().numpy(), 'labels': labels_np}
    rows = []

    specs = [(f'film_r{r}', 'film', {'bottleneck_dim': r}) for r in [1, 2, 4, 8, 16]]
    specs += [('unrestricted', 'black_box', {})]

    for name, kind, model_kwargs in specs:
        print(f'training {name}', flush=True)
        model, latents, history = train_model(
            y, kind,
            TrainConfig(
                steps=args.steps,
                batch_size=args.batch_size,
                seed=args.seed,
                log_every=max(50, args.steps // 10),
            ),
            model_kwargs=model_kwargs,
        )
        x = latents().detach().cpu().numpy()
        metrics = latent_clustering_metrics(x, labels_np, k=5, seed=0)
        base = fm_mse(y, model, latents, n_pairs=5000, seed=123)
        perm = fm_mse(y, model, latents, n_pairs=5000, seed=123, permute_latents=True)
        row = {
            'model': name,
            'bottleneck_dim': np.nan if name == 'unrestricted' else int(name.split('r')[-1]),
            'FM MSE': base,
            'permuted-x MSE': perm,
            'x-use ratio': perm / base,
            'ARI (5-means on x)': metrics['ARI'],
            'NMI': metrics['NMI'],
            '1D silhouette': metrics['silhouette'],
            'model parameters': n_params(model),
        }
        rows.append(row)
        arrays[f'x_{name}'] = x
        arrays[f'history_{name}'] = np.asarray(history, dtype=float)
        if kind == 'film':
            grid = torch.linspace(0.001, 3.999, 500)
            with torch.no_grad():
                arrays[f'code_grid_{name}'] = grid.numpy()
                arrays[f'code_{name}'] = model.state_code(grid).cpu().numpy()
        torch.save(
            {'model': model.state_dict(), 'latents': latents.state_dict(), 'model_kwargs': model_kwargs},
            args.outdir / f'{name}_checkpoint.pt',
        )

    # Also train the unconditional baseline: it measures how much of pairwise
    # FM is predictable from y_t,t even when no representation is available.
    print('training no_latent baseline', flush=True)
    model, latents, history = train_model(
        y, 'no_latent',
        TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            log_every=max(50, args.steps // 10),
        ),
    )
    base = fm_mse(y, model, latents, n_pairs=5000, seed=123)
    rows.append({
        'model': 'no_latent', 'bottleneck_dim': np.nan, 'FM MSE': base,
        'permuted-x MSE': base, 'x-use ratio': 1.0,
        'ARI (5-means on x)': np.nan, 'NMI': np.nan, '1D silhouette': np.nan,
        'model parameters': n_params(model),
    })
    arrays['history_no_latent'] = np.asarray(history, dtype=float)
    torch.save({'model': model.state_dict()}, args.outdir / 'no_latent_checkpoint.pt')

    df = pd.DataFrame(rows).set_index('model')
    df.to_csv(args.outdir / 'bottleneck_metrics.csv')
    (args.outdir / 'bottleneck_metrics.json').write_text(json.dumps(df.to_dict(orient='index'), indent=2))
    np.savez(args.outdir / 'bottleneck_arrays.npz', **arrays)
    print(df.round(4).to_string(), flush=True)
    print('saved to', args.outdir.resolve(), flush=True)


if __name__ == '__main__':
    main()
