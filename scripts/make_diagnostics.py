from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'


def _latent_panel(ax, x, labels, title, seed=123):
    rng = np.random.default_rng(seed)
    for k in range(5):
        vals = np.asarray(x)[labels == k]
        jitter = rng.normal(0.0, 0.055, size=len(vals))
        ax.scatter(np.full(len(vals), k) + jitter, vals, s=13, alpha=0.55)
        m = vals.mean()
        ax.plot([k - 0.22, k + 0.22], [m, m], linewidth=3)
    ax.set_xticks(range(5))
    ax.set_xlabel('true petal')
    ax.set_ylabel('learned scalar x')
    ax.set_ylim(-0.05, 4.05)
    ax.set_title(title)
    ax.grid(alpha=0.15)


def original_latent_plot():
    z = np.load(OUT / 'demo_arrays.npz')
    labels = z['labels']
    names = [('linear', 'Linear additive'), ('additive_mlp', 'Additive MLP'), ('black_box', 'Black-box MLP')]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    rows = []
    for ax, (key, title) in zip(axes, names):
        x = z[f'x_{key}']
        _latent_panel(ax, x, labels, title)
        for k in range(5):
            vals = x[labels == k]
            rows.append({'model': key, 'petal': k, 'mean_x': vals.mean(), 'std_x': vals.std(),
                         'q10': np.quantile(vals, .1), 'median': np.median(vals), 'q90': np.quantile(vals, .9)})
    fig.suptitle('Original methods: learned latent by true petal (labels used only after training)', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'original_latent_by_petal.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / 'original_latent_by_petal.csv', index=False)


def bottleneck_latent_plot():
    z = np.load(OUT / 'bottleneck_sweep' / 'bottleneck_arrays.npz')
    labels = z['labels']
    names = [('film_r1','FiLM r=1'), ('film_r2','FiLM r=2'), ('film_r4','FiLM r=4'),
             ('film_r8','FiLM r=8'), ('film_r16','FiLM r=16'), ('unrestricted','Unrestricted')]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharey=True)
    for ax, (key, title) in zip(axes.ravel(), names):
        _latent_panel(ax, z[f'x_{key}'], labels, title)
    fig.suptitle('Transport-bottleneck sweep, seed 1: learned latent by true petal', y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / 'bottleneck_sweep' / 'latent_by_petal_seed1.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def multiseed_plots():
    d = pd.read_csv(OUT / 'bottleneck_multiseed' / 'all_metrics.csv')
    order = ['film_r1','film_r2','film_r4','film_r8','film_r16','unrestricted']
    labels = ['r=1','r=2','r=4','r=8','r=16','unrestricted']
    d = d[d.model.isin(order)].copy()

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    metrics = [('ARI (5-means on x)', 'ARI (higher is better)'),
               ('FM MSE', 'FM MSE (lower is better)'),
               ('x-use ratio', 'permuted-x / original MSE')]
    rng = np.random.default_rng(4)
    for ax, (metric, ylabel) in zip(axes, metrics):
        for idx, model in enumerate(order):
            vals = d.loc[d.model == model, metric].to_numpy(float)
            jitter = rng.normal(0, .035, len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=28, alpha=.65)
            ax.errorbar(idx, vals.mean(), yerr=vals.std(ddof=1), fmt='o', capsize=4, linewidth=2)
        ax.set_xticks(range(len(order)), labels, rotation=28, ha='right')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.18)
    axes[0].set_ylim(0.4, 1.01)
    fig.suptitle('Five training seeds: compression of the transport family vs latent recovery', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'bottleneck_multiseed' / 'multiseed_summary.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Rate-distortion style view.
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for model, lab in zip(order, labels):
        s = d[d.model == model]
        ax.scatter(s['FM MSE'], s['ARI (5-means on x)'], s=42, alpha=.7, label=lab)
        ax.scatter([s['FM MSE'].mean()], [s['ARI (5-means on x)'].mean()], s=115, marker='X')
    ax.set_xlabel('FM MSE (transport fit; lower is better)')
    ax.set_ylabel('ARI of 5-means on learned x')
    ax.set_ylim(0.4, 1.01)
    ax.grid(alpha=.18)
    ax.legend(ncol=2, fontsize=9)
    ax.set_title('Transport fit versus latent clustering across seeds')
    fig.tight_layout()
    fig.savefig(OUT / 'bottleneck_multiseed' / 'ari_vs_fm.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    original_latent_plot()
    bottleneck_latent_plot()
    multiseed_plots()
    print('wrote diagnostic figures')
