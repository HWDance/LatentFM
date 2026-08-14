import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from latent_transport_fm import make_five_petals, TrainConfig, train_model, fm_mse, latent_clustering_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--n-per-cluster', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--outdir', type=Path, default=Path('outputs'))
    args = p.parse_args()

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    args.outdir.mkdir(parents=True, exist_ok=True)

    y, labels = make_five_petals(n_per_cluster=args.n_per_cluster, seed=0)
    arrays = {'Y': y.cpu().numpy(), 'labels': labels.cpu().numpy()}
    rows = []

    for kind in ['linear', 'additive_mlp', 'black_box']:
        print(f'training {kind}', flush=True)
        model, latents, history = train_model(
            y, kind,
            TrainConfig(steps=args.steps, batch_size=args.batch_size, seed=args.seed, log_every=max(50,args.steps//10))
        )
        x = latents().detach().cpu().numpy()
        metrics = latent_clustering_metrics(x, labels.cpu().numpy(), k=5, seed=0)
        base = fm_mse(y, model, latents, n_pairs=3000, seed=123)
        perm = fm_mse(y, model, latents, n_pairs=3000, seed=123, permute_latents=True)
        rows.append({
            'model': kind,
            'FM MSE': base,
            'permuted-x MSE': perm,
            'x-use ratio': perm/base,
            'ARI (5-means on x)': metrics['ARI'],
            'NMI': metrics['NMI'],
            '1D silhouette': metrics['silhouette'],
        })
        arrays[f'x_{kind}'] = x
        arrays[f'history_{kind}'] = np.asarray(history, dtype=float)
        torch.save({'model': model.state_dict(), 'latents': latents.state_dict()}, args.outdir/f'{kind}_checkpoint.pt')
        if kind == 'additive_mlp':
            grid = torch.linspace(0.001,3.999,500)
            with torch.no_grad():
                curve = model.embed(grid).cpu().numpy()
            curve = curve - curve.mean(0,keepdims=True) + y.mean(0).cpu().numpy()[None,:]
            arrays['additive_grid'] = grid.numpy()
            arrays['additive_curve'] = curve

    df = pd.DataFrame(rows).set_index('model')
    df.to_csv(args.outdir/'demo_metrics.csv')
    (args.outdir/'demo_metrics.json').write_text(json.dumps(df.to_dict(orient='index'), indent=2))
    np.savez(args.outdir/'demo_arrays.npz', **arrays)
    print(df.round(3).to_string(), flush=True)
    print('saved to', args.outdir.resolve(), flush=True)

if __name__ == '__main__':
    main()
