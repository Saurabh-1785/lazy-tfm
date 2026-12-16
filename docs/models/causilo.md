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

## Classification

Causilo classifies through upstream's `CausiloClassifier` using the head under
`classifier/` in the same Hugging Face repository, pinned as
`causilo:v1.0:classifier` (~140 MB, Causilo License v1.0) and
`causilo:v1.5:classifier` (~1.1 GB, Nums AI Model License). Both versions support
up to 10 classes natively and switch automatically to upstream error-correcting
output codes (`ECOC`, recorded in `provenance_["causilo"]["ecoc"]`) when the
context holds more than 10 classes. Classification has no logit temperature
(`softmax_temperature` must stay `"auto"`). Setting `class_shuffle=False` keeps
every member's class ordering unshuffled while still building key/value caches
when `kv_cache=True`. The regressor and classifier share the same repository
revision under separate in-memory cache keys, so switching tasks never evicts
or mixes weights. Note that upstream's `CausiloClassifier` defaults to 4
estimators in `v1.5` (and runs one member per ECOC code row beyond 10 classes),
whereas LAZY defaults to `n_estimators=8` across models.

## Defaults

The table lists the creators' defaults in their `CausiloRegressor`, next to
LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Model version | 1.5 | `version="v1.5"` |
| Ensemble members | 8 | `n_estimators=8` |
| Feature preprocessing | 1.5: per member, a sign flip of each column and one of three views (standardized, robust-scaled, Gaussian ranks); 1.0: in turn, standardized (upstream's `"none"`), Gaussian ranks, robust-scaled and power-transformed | the same (`transforms="auto"`) |
| Feature shuffling | 1.0: a column order per member; 1.5: none, the columns are ordered by their content | the same, whatever `feature_shuffle` says |
| Softmax temperature | none (the output is quantiles) | none (`softmax_temperature="auto"`) |
| Outlier clipping | an arcsinh compression beyond 4 standard deviations | the same (`outlier_threshold="auto"`) |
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
embeds them. It standardizes every column of the standardized view on the
context, and compresses every view with an arcsinh beyond four standard
deviations. In 1.5 it also flips the sign of the target for half of the
members. LAZY keeps all of these.

## Where LAZY differs

LAZY hands `CausiloRegressor` every argument instead of leaving it to the
installed package, and loads the network once from the pinned checkpoint, for
every model that runs on the same device. Upstream would load a copy for each
regressor, after hashing the whole checkpoint file. Under
`transforms="auto"` one upstream regressor runs the whole ensemble. Under an
explicit `transforms` each group of identical members runs as one upstream
member, its first: the standardized view, with no sign flips and the
columns in their given order. A bagged member, or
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

Both versions have a differentiable forward pass, which the gradient methods
of {func}`lazy.interp.explain` and the reducers' training use, under an
explicit `transforms`, such as `transforms=("none",)`. LAZY computes
upstream's standardized view on the graph, in double precision: the
standardization, the two-pass bounds of four standard deviations and the
arcsinh beyond them. In 1.5 it also orders the columns as upstream does, and
sorts within each row the columns that are equal in the context. It
standardizes the targets as upstream does, and then runs upstream's network,
as `predict` runs it. The columns are those that upstream kept at the fit: a
column constant in the fit's context gets no gradient, even in a context that
moves, as when a reducer trains. The view equals upstream's to float32
rounding: bit for bit on the tested tables, and within about $10^{-17}$ at
values next to a column's mean, where the sums run in another order. On a CPU the pass's mean equals
that of `predict` to float64 rounding in 1.0 on a table without missing
values, with and without upstream's key/value cache, and, with the
checkpoint and the cache on a table with missing values, differed by
$5\times 10^{-6}$ of the targets' standard deviation, the float32 rounding
of upstream's cached context and of its chunks of queries, which upstream
sizes by the free memory, so the figure can vary from run to run; it equals it to float64 rounding in 1.5 ($2\times 10^{-16}$ of it with the checkpoint, on 100
context rows of 3 columns). On an RTX 5080 GPU, under upstream's float16
autocast, 1.0's agree within $2\times 10^{-3}$ of it when the pass puts the
context on the graph and `predict` reads it from the cache, and to float64
rounding when both read the cache or neither does. 1.5's differed by
$2\times 10^{-3}$ to $7\times 10^{-3}$ of it in every case measured, with
the checkpoint on 160 to 3,000 context rows of 4 to 8 columns: there `predict` runs upstream's fused kernels, which run
only without autograd, and the pass runs their torch equivalents, so they
round apart in float16.

Causilo 1.5 ranks each value among the context's values of its column inside
its network, so the gradient methods smooth the ranks of the queries (see
[Models that rank their inputs](../guide/interpretability.md#models-that-rank-their-inputs)).
Where two columns are equal in a context row, 1.5's sort of the two is a kink
of the pass in the context: with the checkpoint, the gradient of the mean in
such a column was up to 300 times the largest in a column without an equal
one, of opposite signs in the two columns.

Causilo 1.5's own recipe (`transforms="auto"`, the default) has a
differentiable pass too, so `LazyModel("causilo")` needs no change of recipe
for the gradient methods, `explain_context` or the adaptive reducer. LAZY
computes the three views on the graph from the context it is given: the
standardized view as above; the robust view, the standardized column less its
median, over its interquartile range, soft-clipped at 3 and bounded as the
standardized view; and the Gaussian ranks. A column whose mean or standard
deviation overflows float64, as with values of about $10^{154}$ and above,
is standardized as upstream does it, in units of the power of two $u$ at or
below its largest magnitude $m$. Its center $c$ is the mean of its values
over $u$, clipped to $\pm m/u$, times $u$. Its scale $s$ is the standard
deviation of those values about $r$, the mean of their deviations from
$c/u$, at most $m/u$, times $u$, plus $10^{-6}$. A value $x$ becomes
$(x/2 - c/2)/(s/2) - r u/s$. The unit and the bound take no gradient.
Where the standardized value of a query value $x$ overflows float64, as
that of $10^{306}$ in a column of a standard deviation of $10^{-3}$ does,
the standardized view is the bound of its sign plus or minus
$\log|x/2 - c/2| - \log s + \log 4$, with $c$ and $s$ the column's center
and scale, as upstream computes it, and the robust view is 3 of its sign
before its bounds, with a gradient of 0 in $x$.
LAZY flips the signs of each member's columns and target as upstream's plan
says, runs every member through upstream's network, and combines their
quantiles as `predict` does: it negates and reverses the quantiles of a
member whose target was flipped, drops a quarter of the members at each end of every level, and averages the
rest in double precision. Each view equals upstream's bit for bit on the
tested tables, missing values among them. A Gaussian rank is a step function
of a context value, so the ranks of the context take no gradient, and their
normal quantiles, their standardization and their bounds are those that
upstream fits on the context. The rank of a query value is linear between
consecutive context values, as upstream interpolates it, so its gradient
reaches the query value and the two context values on either side of it;
beyond the context's range the rank is constant. The network then ranks each
view's values again, and the gradient methods smooth those ranks of the
queries, as above. On a CPU the pass's mean equals that of `predict` to
float64 rounding when both read upstream's key/value cache or neither does,
with the random test network and with the checkpoint (8 members, on 80 and
100 context rows of 3 columns, with and without missing values). When the
pass puts the context on the graph and `predict` reads it from the cache,
they agree within $5\times 10^{-7}$ of the targets' standard deviation with
the checkpoint: upstream's own `predict` differs by as much with and without
its cache. The pass runs the members one at a time, and the backward pass
runs each member again rather than keep its activations, so its memory does
not grow with `n_estimators`: on a CPU, with the checkpoint on 200 context
and 200 query rows of 8 columns, the backward pass of the log-likelihood
peaked 3.4 GiB above the loaded model with 1 member and 3.6 GiB with 8. On
an RTX 5080 GPU, with 200 query rows of 8 columns, the pass with
8 members peaked at 3.5 GiB on 200 context rows, against 3.2 GiB with 1, and
at 7.0 GiB on 1,000 context rows; on 3,000 context rows it ran out of the
GPU's 16 GB with the context on the graph, which one member's attention
fills, and peaked at 4.8 GiB with a constant context, which upstream's cache
holds once per member, as when the adaptive reducer trains. Upstream sizes its chunks of each stage by the free memory; within
a pass LAZY reads that budget once, so the backward pass chunks each member
as the forward pass did. For the same reason the pass builds a constant
context's cache through upstream's direct path, on the device, and never
streams it from the host, which upstream's `predict` may do on a GPU for a
large context.

Causilo 1.0's own recipe has a differentiable pass too. Its members cycle
through four views of the columns: standardized (upstream's `"none"`),
Gaussian ranks, robust and power. Each member but the first reads the
columns in an order of its own, and `predict` averages the members'
quantiles. LAZY fits upstream's normalizer of each view again on the context
it is given, without a gradient, and computes the view on the graph, with
the statistics of upstream's fit as their values:

- the standardized view, as above;
- the Gaussian ranks, as in 1.5;
- the robust view: the standardized column less its median, over its
  interquartile range, scaled to a standard normal's (divided by about
  1.349), as scikit-learn's `RobustScaler(unit_variance=True)` fits them;
- the power view: a Yeo-Johnson power of the standardized column, then a
  standardization on the context. A query value whose power is too large
  for float64 is missing, as in upstream's view.

Each statistic takes the gradient of its arithmetic on the graph, and each
Yeo-Johnson power the gradient of its fit, from the implicit function
theorem. Then each view is bounded and compressed as the standardized view
is. Each view equals upstream's bit for bit on the tested tables, missing
values among them. LAZY fits on a table laid out in memory as upstream's,
since numpy's sums, and so the fitted statistics, round by the layout. The
pass runs every member, in its order of the columns, one at a time, and
averages their quantiles, as `predict` does. On a CPU the pass's mean equals
that of `predict` to float64 rounding with the random test network (1 to 8
and 16 members, with and without missing values and upstream's cache), and
with the checkpoint (8 members, on 80 and 100 context rows of 3 columns),
within $5\times 10^{-16}$ of the targets' standard deviation. On a CPU, with the checkpoint on 200 context and 200 query rows
of 8 columns, the backward pass of the log-likelihood peaked 0.55 GiB above
the process before the pass with 1 member, and the same with 8; it took
1.2 s and 4.4 s.

The pass reads a missing value, `NaN`, in the context or in the queries, as
`predict` does: the view keeps it missing, and the network embeds it. A
missing value has a gradient of 0, and the other values finite ones. In 1.5,
the smoothed rank of a query value counts only the present context values of
its column, as upstream's rank does, and a missing query value keeps
upstream's rank, which is missing. On a CPU, with the checkpoints on 80
context rows of 5 columns and missing values in the context and the queries,
the pass's mean differed from that of `predict` by $5\times 10^{-6}$ of the
targets' standard deviation in 1.0 with upstream's key/value cache, and
equals it to float64 rounding in 1.0 without the cache and in 1.5.

LAZY freezes the weights of each network that its estimators share as the
network loads. Since torch multiplies some inputs by a frozen weight with
another kernel, which rounds differently in float32, freezing at load has
the pass and `predict` run the same kernels, and a prediction is the same
before and after a pass. Upstream freezes no weight. On a CPU our prediction
equals that of `CausiloRegressor` loading the same checkpoint itself bit for
bit in 1.5, whose multiplications keep their kernel, and within
$3\times 10^{-6}$ of the targets' standard deviation in 1.0, with 5 members,
200 context and 60 query rows (causilo 1.5.1, torch 2.14.0, 4 threads). On
an NVIDIA GB10's Arm CPU the cached and uncached
quantiles agree within $3\times 10^{-6}$ of their spread, and a query
predicted on its own differs by about $10^{-5}$ of it. On the GB10's GPU, in
float16, both differ by up to about $3\times 10^{-2}$ of the spread for a
single-member Causilo 1.5. The distribution itself is the piecewise-linear
cumulative distribution through the 999 quantiles, with the 0.1% of
probability beyond each outermost quantile spread evenly over one quantile
spacing past it. Its native grid is 1,500 equal bins over the range of the
context targets, padded by 25% on each side.
