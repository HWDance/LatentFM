from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
BOUT = OUT / 'bottleneck_sweep'


def _latent_panel(ax, x, labels, title, seed=123):
    rng = np.random.default_rng(seed)
    for k in range(5):
        vals = np.asarray(x)[labels == k]
        jitter = rng.normal(0.0, 0.055, size=len(vals))
        ax.scatter(np.full(len(vals), k) + jitter, vals, s=9, alpha=0.35)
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
    fig.suptitle('N=2500, 10k updates: learned latent by true petal', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'original_latent_by_petal.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / 'original_latent_by_petal.csv', index=False)


def bottleneck_latent_plot():
    z = np.load(BOUT / 'bottleneck_arrays.npz')
    orig = np.load(OUT / 'demo_arrays.npz')
    labels = z['labels']
    names = [('film_r1','FiLM r=1'), ('film_r2','FiLM r=2'), ('film_r4','FiLM r=4'),
             ('film_r8','FiLM r=8'), ('film_r16','FiLM r=16')]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharey=True)
    for ax, (key, title) in zip(axes.ravel()[:5], names):
        _latent_panel(ax, z[f'x_{key}'], labels, title)
    _latent_panel(axes.ravel()[5], orig['x_black_box'], labels, 'Black-box MLP (notebook 1)')
    fig.suptitle('Transport bottlenecks versus unrestricted black-box: latent by petal', y=1.01)
    fig.tight_layout()
    fig.savefig(BOUT / 'latent_by_petal.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def convergence_plots():
    d = pd.read_csv(OUT / 'demo_checkpoint_metrics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for model in ['linear','additive_mlp','black_box']:
        s=d[d.model==model]
        axes[0].plot(s.step, s['FM MSE'], marker='o', label=model)
        axes[1].plot(s.step, s['ARI (5-means on x)'], marker='o', label=model)
        axes[2].plot(s.step, s['petal R2'], marker='o', label=model)
    axes[0].set_yscale('log'); axes[0].set_ylabel('fixed-pair FM MSE')
    axes[1].set_ylabel('ARI (5-means on x)'); axes[1].set_ylim(-.02,1.02)
    axes[2].set_ylabel('petal $R^2$'); axes[2].set_ylim(-.02,1.02)
    for ax in axes:
        ax.set_xlabel('training update'); ax.grid(alpha=.18)
    axes[0].legend()
    fig.suptitle('Original models: transport fit and latent recovery over training', y=1.02)
    fig.tight_layout(); fig.savefig(OUT/'original_convergence.png',dpi=180,bbox_inches='tight'); plt.close(fig)

    f = pd.read_csv(BOUT / 'bottleneck_checkpoint_metrics.csv')
    # Bring the exact first-notebook black-box trajectory into this comparison.
    bb = d[d.model=='black_box'].copy()
    keep = ['model','step','FM MSE','ARI (5-means on x)','petal R2']
    fsmall = f[[c for c in keep if c in f.columns]].copy()
    comp = pd.concat([fsmall, bb[keep]], ignore_index=True, sort=False)
    order = ['film_r1','film_r2','film_r4','film_r8','film_r16','black_box','no_latent']
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    for model in order:
        s=comp[comp.model==model]
        if len(s)==0: continue
        axes[0].plot(s.step, s['FM MSE'], marker='o', label=model)
        if model!='no_latent':
            axes[1].plot(s.step, s['ARI (5-means on x)'], marker='o', label=model)
            axes[2].plot(s.step, s['petal R2'], marker='o', label=model)
    axes[0].set_yscale('log'); axes[0].set_ylabel('fixed-pair FM MSE')
    axes[1].set_ylabel('ARI (5-means on x)'); axes[1].set_ylim(-.02,1.02)
    axes[2].set_ylabel('petal $R^2$'); axes[2].set_ylim(-.02,1.02)
    for ax in axes:
        ax.set_xlabel('training update'); ax.grid(alpha=.18)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle('FiLM transport bottlenecks: convergence and clustering', y=1.02)
    fig.tight_layout(); fig.savefig(BOUT/'convergence.png',dpi=180,bbox_inches='tight'); plt.close(fig)


def final_comparison():
    orig = pd.read_csv(OUT/'demo_metrics.csv', index_col=0)
    film = pd.read_csv(BOUT/'bottleneck_metrics.csv', index_col=0)
    orig.index = ['linear','additive_mlp','black_box']
    combined = pd.concat([orig, film], axis=0, sort=False)
    combined.to_csv(BOUT/'all_methods_final_metrics.csv')


if __name__ == '__main__':
    original_latent_plot()
    bottleneck_latent_plot()
    convergence_plots()
    final_comparison()
    print('wrote diagnostic figures and combined final table')
