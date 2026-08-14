# Latent Transport Flow Matching

Minimal PyTorch experiments for learning a **scalar latent coordinate** jointly with pairwise flow matching on a five-petal dataset.

Training receives only observations `Y in R^2`. The true petal labels are held out and used solely for post-hoc evaluation.

For a random pair `(i,j)` and `t ~ U[0,1]`,

```text
Y_t = (1-t) Y_i + t Y_j
u   = Y_j - Y_i
```

and the per-observation scalar coordinates `x_i in (0,4)` are optimized jointly with the velocity-field parameters. The `(0,4)` restriction is only a coordinate gauge; there is no prior, cluster loss, label loss, or target locations at 0,1,2,3,4.

## Original models

- `linear`: additive linear cocycle, `v = A (x_j-x_i)`.
- `additive_mlp`: nonlinear additive translation cocycle, `v = a(x_j)-a(x_i)`.
- `black_box`: unrestricted MLP `v(Y_t,t,x_i,x_j)`.

The exact original-run latent distributions by true petal are saved in `outputs/original_latent_by_petal.png` and `.csv`.

## Transport-bottleneck experiment

`BottleneckFiLMFM` keeps the observation-space model expressive, but compresses all dependence on the scalar latent pair through

```text
eta(x_i,x_j) = a(x_j) - a(x_i) in R^r,
```

where `r` is swept over `{1,2,4,8,16}`. `eta` FiLM-modulates every hidden layer of a shared MLP in `(Y_t,t)`. This is an additive *conditioning-code* restriction; it does not claim that the resulting endpoint flow is itself an exact cocycle.

The main comparison is against the unrestricted pair-conditioned MLP. A `no_latent` baseline measures how much pairwise FM can predict from `(Y_t,t)` alone.

### Run

```bash
pip install -e .
python scripts/run_bottleneck_sweep.py --steps 1000 --seed 1
python scripts/make_diagnostics.py
pytest -q
```

The source notebook is `notebooks/transport_bottleneck_sweep.ipynb`; set `RUN_TRAINING=True` in the notebook to retrain. The checked-in executed notebook opens immediately with the completed results.

### Current five-seed result

With 500 observations (100 per petal), 1,000 updates per fit and seeds 0--4, the mean ARI of post-hoc 5-means on the learned scalar coordinate was approximately:

```text
FiLM r=1       0.943 +/- 0.028
FiLM r=2       0.893 +/- 0.088
FiLM r=4       0.869 +/- 0.102
FiLM r=8       0.879 +/- 0.080
FiLM r=16      0.884 +/- 0.104
unrestricted   0.750 +/- 0.163
```

The `r=1` model has a worse FM MSE than `r>=2` but the best and most stable clustering. This is consistent with a transport-fit / representation-compression tradeoff, although the experiment is only a synthetic proof of concept and is not an identifiability result.

See:

- `outputs/bottleneck_multiseed/multiseed_summary.png`
- `outputs/bottleneck_multiseed/ari_vs_fm.png`
- `outputs/bottleneck_sweep/latent_by_petal_seed1.png`
- `outputs/original_latent_by_petal.png`
