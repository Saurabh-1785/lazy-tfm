# Causilo

Causilo, from Nums AI, is a tabular foundation model used in context. For
regression it predicts 999 quantiles of the target, at levels 0.001 to 0.999,
from which LAZY builds the distribution. It has two releases, which LAZY loads
as versions `v1.5` (the default, 277 million parameters) and `v1.0` (37
million parameters). The weights of both are released under licenses that
allow only research, testing and evaluation: commercial or production use of
the model or of its outputs needs a separate license from Nums AI. The code
of the `causilo` package is under Apache-2.0.

```python
model = lazy.LazyModel("causilo")                  # Causilo 1.5
model = lazy.LazyModel("causilo", version="v1.0")  # on a CPU
```

**Paper:** [Causilo Technical Report](https://arxiv.org/abs/2609.22866) (Cho et
al. 2026). **Code:** [nums-ai/causilo](https://github.com/nums-ai/causilo).
**Weights:** [nums-ai/causilo-1.5](https://huggingface.co/nums-ai/causilo-1.5)
under the Nums AI Model License, and
[nums-ai/causilo](https://huggingface.co/nums-ai/causilo) (1.0) under the
Causilo License v1.0.

## Installation

The extra installs the `causilo` package from PyPI:

```console
pip install 'lazy-tfm[causilo]'
```

LAZY was validated on release 1.5.1, the extra's lowest version. LAZY pins
the checkpoint revisions that release pins.

## Defaults

The table lists the creators' defaults in their `CausiloRegressor`, next to
LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Model version | 1.5 | `version="v1.5"` |
| Ensemble members | 8 | `n_estimators=8` |
| Feature preprocessing | 1.5: per member, a sign flip of each column and one of three views (standardized, robust-scaled, Gaussian ranks); 1.0: none, Gaussian ranks, a robust scaling and a power transform, in turn | the same (`transforms="auto"`) |
| Feature shuffling | 1.0: a column order per member; 1.5: none, the columns are ordered by their content | the same, whatever `feature_shuffle` says |
| Softmax temperature | none (the output is quantiles) | none (`softmax_temperature="auto"`) |
| Outlier clipping | 1.5: an arcsinh compression beyond 4 standard deviations; 1.0: none | the same (`outlier_threshold="auto"`) |
| Combining the members | 1.5: mean of the quantiles, dropping a quarter of the members at each end of every level; 1.0: plain mean | the same |
| Categorical columns | encoded as ordinal codes, with a log-count column for a column of more than 50 categories | the same, for the columns `categorical_features` marks (pandas `category` columns by default) |
| Key/value cache | off (`use_kv_cache=False`) | on (`kv_cache=True`) |
| Mixed precision | float16 autocast on a CUDA GPU, always | the same (`mixed_precision=True`, which a CUDA GPU requires) |
| Random seed | 42 | `random_state=0` |
| Row subsampling | none (`max_context=None`) | none (`bag_size=None`) |

## Built-in standardizations

Causilo standardizes the target on the context in double precision and maps
the predicted quantiles back to the original units. It drops the columns that
are constant in the context, and passes missing values to the network, which
embeds them. In 1.5 it also flips the sign of the target for half of the
members, standardizes every column and compresses it with an arcsinh beyond
four standard deviations. LAZY keeps all of these.

## Where LAZY differs

LAZY hands `CausiloRegressor` every argument instead of leaving it to the
installed package, and loads the network once from the pinned checkpoint, for
every model that runs on the same device. Upstream would load a copy for each
regressor, after hashing the whole checkpoint file. Under
`transforms="auto"` one upstream regressor runs the whole ensemble. Under an
explicit `transforms` each group of identical members runs as one upstream
member, its first: the standardized view in 1.5, no normalization in 1.0,
with no sign flips and the columns in their given order. A bagged member, or
one with a subset of the columns (`max_features`), also runs as upstream's
first member, and LAZY permutes its columns when `feature_shuffle=True`. The
groups are combined by a mean of their quantile functions, weighted by their
members. Causilo 1.5 runs at most $2^{d+1}$ distinct members for $d$ columns,
so with few columns it runs fewer members than asked; `provenance_` records
how many ran.

We hand Causilo a categorical column as a pandas categorical of LAZY's codes,
so that its ordering of the categories by value follows the order of
`categories_`, and a category unseen in the context reaches it as a missing
value. On CUDA, Causilo runs every stage but the feature embedding under
float16 autocast, and 1.5 computes the output projection of each feed-forward
layer in bfloat16 on a GPU with native bfloat16; neither can be turned off, so
on CUDA `mixed_precision=False` is refused and `device="auto"` then runs on
the CPU. A pickle leaves out each upstream regressor, whose own pickle works
only with the same package versions and the checkpoint at the same path, and
the first prediction refits it from the context it keeps, to the same answer.

On a CPU, and on an NVIDIA GB10 GPU, our prediction equals that of
`CausiloRegressor` loading the same checkpoint itself, bit for bit, for both
versions, with 5 members, 200 context and 60 query rows (causilo 1.5.1,
torch 2.14.0, 4 threads). On the GB10's Arm CPU the cached and uncached
quantiles agree within $3\times 10^{-6}$ of their spread, and a query
predicted on its own differs by about $10^{-5}$ of it. On the GB10's GPU, in
float16, both differ by up to about $3\times 10^{-2}$ of the spread for a
single-member Causilo 1.5. The distribution itself is the piecewise-linear
cumulative distribution through the 999 quantiles, with the 0.1% of
probability beyond each outermost quantile spread evenly over one quantile
spacing past it. Its native grid is 1,500 equal bins over the range of the
context targets, padded by 25% on each side.
