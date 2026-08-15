"""Internal helper: train exactly one model in a fresh process.

Using a fresh process per model keeps long CPU PyTorch sweeps reliable in the
hosted notebook environment and makes each checkpoint file independently
reproducible.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from latent_transport_fm import make_five_petals, TrainConfig, train_model, fm_mse, latent_clustering_metrics


def checkpoint_grid(steps):
    base = [100, 250, 500, 1000, 2000, 3000, 4000, 5000, 7500, 10000]
    return [s for s in base if s <= steps] + ([] if steps in base else [steps])


def metric_dict(y, labels_np, model, latents, eval_pairs=5000):
    x = latents().detach().cpu().numpy()
    metrics = latent_clustering_metrics(x, labels_np, k=5, seed=0)
    base = fm_mse(y, model, latents, n_pairs=eval_pairs, seed=123)
    perm = fm_mse(y, model, latents, n_pairs=eval_pairs, seed=123, permute_latents=True)
    return {
        'FM MSE': base,
        'permuted-x MSE': perm,
        'x-use ratio': perm / max(base, 1e-12),
        'ARI (5-means on x)': metrics['ARI'],
        'NMI': metrics['NMI'],
        'cluster accuracy': metrics['cluster_accuracy'],
        'petal R2': metrics['petal_r2'],
        'true-petal silhouette': metrics['true_petal_silhouette'],
        'min gap / pooled SD': metrics['min_gap_over_pooled_sd'],
        '5-means silhouette': metrics['kmeans_silhouette'],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--bottleneck-dim', type=int)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--n-per-cluster', type=int, default=500)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--eval-pairs', type=int, default=10000)
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--no-cluster-metrics', action='store_true')
    args = p.parse_args()

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    args.outdir.mkdir(parents=True, exist_ok=True)

    y, labels = make_five_petals(n_per_cluster=args.n_per_cluster, seed=0)
    labels_np = labels.cpu().numpy()
    model_kwargs = {'bottleneck_dim': args.bottleneck_dim} if args.kind == 'film' else {}
    checkpoints = checkpoint_grid(args.steps)

    if args.no_cluster_metrics:
        def callback(model, latents, step):
            return {'FM MSE': fm_mse(y, model, latents, n_pairs=args.eval_pairs, seed=123)}
    else:
        def callback(model, latents, step):
            return metric_dict(y, labels_np, model, latents, eval_pairs=args.eval_pairs)

    model, latents, history, cp = train_model(
        y, args.kind,
        TrainConfig(steps=args.steps, batch_size=args.batch_size, seed=args.seed, log_every=100),
        model_kwargs=model_kwargs,
        checkpoint_steps=checkpoints,
        checkpoint_callback=callback,
    )

    x = latents().detach().cpu().numpy()
    arrays = {
        'Y': y.cpu().numpy(),
        'labels': labels_np,
        'x': x,
        'history': np.asarray(history, dtype=float),
    }
    if args.kind == 'additive_mlp':
        grid = torch.linspace(0.001, 3.999, 500)
        with torch.no_grad():
            curve = model.embed(grid).cpu().numpy()
        curve = curve - curve.mean(0, keepdims=True) + y.mean(0).cpu().numpy()[None, :]
        arrays['additive_grid'] = grid.numpy()
        arrays['additive_curve'] = curve
    if args.kind == 'film':
        grid = torch.linspace(0.001, 3.999, 500)
        with torch.no_grad():
            arrays['code_grid'] = grid.numpy()
            arrays['code'] = model.state_code(grid).cpu().numpy()

    final = dict(cp[-1])
    final['model parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    np.savez(args.outdir / f'{args.name}_run.npz', **arrays)
    pd.DataFrame(cp).to_csv(args.outdir / f'{args.name}_checkpoints.csv', index=False)
    (args.outdir / f'{args.name}_final.json').write_text(json.dumps(final, indent=2))
    torch.save(
        {'model': model.state_dict(), 'latents': latents.state_dict(), 'model_kwargs': model_kwargs,
         'steps': args.steps, 'n_per_cluster': args.n_per_cluster, 'seed': args.seed},
        args.outdir / f'{args.name}_checkpoint.pt',
    )
    print(json.dumps({'name': args.name, **final}, indent=2), flush=True)


if __name__ == '__main__':
    main()
