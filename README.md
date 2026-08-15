# Latent Transport Flow Matching

Minimal PyTorch experiments for learning a **scalar latent coordinate** jointly with pairwise flow matching on a synthetic five-petal dataset.

Training receives only observations `Y in R^2`. True petal labels are held out and used solely for post-hoc evaluation.

For a random pair `(i,j)` and `t ~ U[0,1]`,

```text
Y_t = (1-t) Y_i + t Y_j
u   = Y_j - Y_i
```

and the per-observation scalar coordinates `x_i in (0,4)` are optimized jointly with the velocity-field parameters. The `(0,4)` restriction fixes a coordinate gauge; there is no cluster loss, label loss, or target locations at 0,1,2,3,4.

## Current replication protocol

All checked-in notebook results use:

```text
N = 2500 observations = 500 / petal
updates = 10000
batch size = 256
seed = 1
fixed evaluation pairs = 10000
checkpoints = 100, 250, 500, 1000, 2000, 3000, 4000, 5000, 7500, 10000
```

At each checkpoint we record fixed-pair FM MSE plus post-hoc latent diagnostics. ARI, NMI, aligned cluster accuracy, and petal R2 use all 2500 observations; silhouette metrics use a deterministic 1000-point subsample at this N for computational efficiency. Labels never affect training.

Clustering diagnostics include:

- ARI and NMI of 5-means on the learned scalar `x`;
- permutation-aligned 5-means cluster accuracy;
- **petal R2**: fraction of scalar-latent variance explained by true petal membership;
- true-petal silhouette;
- minimum gap between petal mean-`x` values divided by pooled within-petal SD;
- the FM MSE increase after permuting `x` across observations (`x-use ratio`).

## Models

### Original three

- `linear`: additive linear translation, `v = A (x_j-x_i)`.
- `additive_mlp`: nonlinear additive translation, `v = a(x_j)-a(x_i)`.
- `black_box`: unrestricted MLP `v(Y_t,t,x_i,x_j)`.

The additive MLP has a principal-curve-like interpretation because iid pair training minimizes pairwise differences of the residual `Y-a(x)`. The larger/longer runs show an important caveat: a very low FM loss does **not** imply that the scalar parameterization is a clean petal coordinate; the curve may fold and reuse distant values of `x`.

### FiLM transport bottlenecks

`BottleneckFiLMFM` keeps the observation-space model expressive but compresses all pair-specific dependence through

```text
eta(x_i,x_j) = a(x_j) - a(x_i) in R^r,
```

with `r in {1,2,4,8,16}`. `eta` FiLM-modulates every hidden block of a shared MLP in `(Y_t,t)`. This is an additive conditioning-code restriction; the resulting endpoint maps are not automatically an exact cocycle.

## Main N=2500 / 10k result

| model | FM MSE | ARI | cluster acc. | petal R2 |
|---|---:|---:|---:|---:|
| linear | 2.0295 | 0.5321 | 0.7048 | 0.9289 |
| additive MLP | 0.0234 | 0.3511 | 0.5432 | 0.2290 |
| black-box MLP | 0.0150 | 0.9568 | 0.9824 | 0.8959 |
| **FiLM r=1** | 0.0416 | **0.9713** | **0.9884** | **0.9833** |
| **FiLM r=2** | **0.0109** | **0.9654** | **0.9860** | **0.9774** |
| FiLM r=4 | 0.0148 | 0.9092 | 0.9612 | 0.7712 |
| FiLM r=8 | 0.0139 | 0.8579 | 0.9344 | 0.5818 |
| FiLM r=16 | 0.0180 | 0.7973 | 0.8992 | 0.4781 |
| no latent | 1.7490 | -- | -- | -- |

The main empirical pattern is that **better FM fit is not equivalent to better latent recovery**. The narrow `r=1`/`r=2` conditioning channels give the cleanest petal clustering, while higher-dimensional conditioning fits transport at least as well but gives weaker scalar representations. The unrestricted black-box also becomes very strong with sufficient data/training.

## Notebooks

Only the two **executed** notebooks are checked in; their names do not use an `_executed` suffix:

- `notebooks/demo_5_petals.ipynb`: original three methods, checkpoint convergence, latent-by-petal diagnostics, additive-MLP curve.
- `notebooks/transport_bottleneck_sweep.ipynb`: FiLM sweep, checkpoint convergence, latent-by-petal diagnostics, and a final table comparing directly against all first-notebook methods.

## Re-run

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python scripts/run_experiment.py \
  --steps 10000 --n-per-cluster 500 --batch-size 256 --seed 1 --eval-pairs 10000

python scripts/run_bottleneck_sweep.py \
  --steps 10000 --n-per-cluster 500 --batch-size 256 --seed 1 --eval-pairs 10000

python scripts/make_diagnostics.py
pytest -q
```

The long-run scripts train each model in a fresh subprocess for reliability in CPU/Jupyter environments.
