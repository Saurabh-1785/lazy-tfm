# Kumo Tabular

Kumo Tabular, from NVIDIA, is a tabular foundation model which, according to
NVIDIA's announcement, is pretrained only on synthetic tables drawn from
structural causal models. It works in two stages.
It first turns each row into a fixed-size vector with an encoder that
alternates attention across the rows of each column (an induced set attention,
in which the query rows see only the context rows) with attention across the
columns of each row, and then passes the rows to a transformer that does
in-context learning, in which the query rows attend to the context rows. Each
cell enters the encoder through learned Fourier features of its value, with a
learned embedding for a missing value, and the attention logits are scaled by
the logarithm of the table size, which NVIDIA introduced so that the attention
stays as concentrated on large tables as on small ones. For regression it
predicts 999 quantiles of the target, at levels 0.001 to 0.999, from which LAZY
builds the distribution. It comes in three sizes,
from 28 million to 216 million parameters, which LAZY loads as versions
`v1-small`, `v1-medium` and `v1-large` (the default), and its weights are
released under a license that permits commercial use.

```python
model = lazy.LazyModel("kumo")                       # Kumo Tabular Large
model = lazy.LazyModel("kumo", version="v1-small")   # on a CPU
```

**Announcement:** [NVIDIA Kumo Tabular Sets a New Accuracy-Efficiency Frontier
for Tabular Prediction](https://huggingface.co/blog/nvidia/kumo-tabular)
(there is no paper yet). **Code:**
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models).
**Documentation:**
[nvidia.github.io/structured-data-models](https://nvidia.github.io/structured-data-models).
**Weights:** [nvidia/Kumo-Tabular on Hugging
Face](https://huggingface.co/nvidia/Kumo-Tabular), under the OpenMDW License
1.1.

## Installation

Kumo Tabular is part of NVIDIA's `structured-data-models` package (imported as
`sdm`), which the extra installs from PyPI:

```console
pip install 'lazy-tfm[kumo]'
```

LAZY was validated on release 0.3.0, the extra's lowest version, at commit
[c4e6485](https://github.com/NVIDIA/structured-data-models/commit/c4e648505c09bbd54768618223b0b8f91b296313).

## Classification

Kumo Tabular classifies with its size-specific classifier weights pinned as
`kumo:v1-small:classifier` (~110 MB), `kumo:v1-medium:classifier` (~250 MB) and
`kumo:v1-large:classifier` (~850 MB), all under OpenMDW-1.1. Up to 10 classes run
through the native classification head (`trim_fraction=0.0`, averaging logits across all
members); more than 10 classes switch automatically to upstream error-correcting
output codes (`ECOC`, recorded in `provenance_["kumo"]["ecoc"]`), with random
codebooks drawn on the CPU generator so CPU and GPU ensembles stay aligned.
`softmax_temperature` stays `"auto"`, and `class_shuffle=False` disables
`ShuffleCategories(method="shift")`. Regressor and classifier weights stay
separately cached in memory.

## Defaults

The table lists the creators' defaults in their `KumoTabular` model and its
default recipe, next to LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Model size | large | `version="v1-large"` |
| Ensemble members | 8 in the model card; 8 (small, medium) and 16 (large) in NVIDIA's benchmarks | `n_estimators=8` |
| Feature preprocessing | none, a power transform, a robust scaling with a soft clip at 3, and a Gaussian rank transform, in turn | the same (`transforms="auto"`) |
| Feature shuffling | Latin-square permutations | the same (`feature_shuffle=True`) |
| Softmax temperature | none (the output is quantiles) | none (`softmax_temperature="auto"`) |
| Outlier clipping | two-pass soft clip at 4 standard deviations | the same (`outlier_threshold="auto"`) |
| Combining the members | mean of the quantiles, dropping the highest and lowest 20% of members at each level | the same, over every member (a plain mean under an explicit `transforms`) |
| Categorical columns | encoded by the recipe when the input marks them | the same, for the columns `categorical_features` marks (pandas `category` columns by default) |
| Key/value cache | off in a single call, on with `fit` and `predict` | on (`kv_cache=True`) |
| Mixed precision | float16 autocast on a GPU | the same on a CUDA GPU, float32 on an Apple GPU (`mixed_precision=True`) |
| Random seed | none (42 in NVIDIA's benchmarks) | `random_state=0` |
| Row subsampling | none | none (`bag_size=None`) |

## Built-in standardizations

Kumo Tabular z-scores the target on the context, flips its sign at random for
each member, and maps the predicted quantiles back to the original units. The
features go through a fixed pipeline before the network: constant columns are
dropped, every column is z-scored on the context in double precision and
clipped at 100 standard deviations, then each member applies its own
transform and soft-clips outliers at 4 standard deviations, flips the sign of
each column with probability one half, and shuffles the columns, after which
at most 500 columns are kept. There is no imputation step, since the network
embeds a missing value itself. LAZY keeps all of these.

## Where LAZY differs

We write NVIDIA's recipe out in `lazy.models.kumo` instead of reading it from
the installed package, so an upgrade of `sdm` cannot change what
`transforms="auto"` runs. We use 8 members for every size, the same seed (0)
as every other model. We hand Kumo a categorical column as its codes, with
the categories valued by their codes, so that NVIDIA's ordering of the
categories by value follows LAZY's order of `categories_`: the same order for
a column that is not of pandas' `category` type, or whose categories are
sorted, as pandas sorts them by default. We also
standardize the target in double precision before Kumo standardizes it again
(a bag whose targets are all equal is left unscaled), since a narrow spread
about a large offset can be rounded away in single precision. The members' quantiles are
combined by NVIDIA's trimmed mean, which we take over every member of the
ensemble at once, so that a bagged ensemble, whose members run one at a time,
is combined in the same way as one that runs in a single call. Under an
explicit `transforms`, the recipe's extras are dropped as on every other model:
the soft clip is off unless `outlier_threshold` is given, and the members are
combined by a plain mean, which `trim_fraction_` records. The random sign
flips of the columns and the target stay, because they are part of how the
network is run and not a choice of the recipe.

On a CPU, our prediction with the small size matches NVIDIA's own
implementation to about $2\times 10^{-7}$ in the units of the target, with 5
members, on the 200 context and 60 query rows of the synthetic problem in the
first Kumo test (commit bd0bb9e; see [Measurement
setup](../guide/scaling.md#measurement-setup)). The cached and uncached predictions agree to float rounding on
a CPU. A query predicted on its own takes a
different matrix-multiply path and differs by up to about $10^{-6}$ of the
quantiles' spread, and a bagged member with missing values whose columns LAZY
permutes differs by up to about $2\times 10^{-5}$ of it on an Intel CPU, and
less on an AMD one. On a GPU, the cached and
uncached quantiles of the large size differ by at most $5\times 10^{-4}$ in the
units of the target (0.6% of a row's quantile spread) on the 300 context and 50 test rows of
the golden problem, which we attribute to float16 rounding (see [Measurement
setup](../guide/scaling.md#measurement-setup)).
The checkpoint is read from a pinned revision of the Hugging Face repository
instead of through upstream's download. The distribution itself is the
piecewise-linear cumulative distribution through the 999 quantiles, with the
0.1% of probability beyond each outermost quantile spread evenly over one
quantile spacing past it, so that a fine grid shows no spike there. Its native
grid is 1,500 equal bins over the range of the context targets, padded by 25%
on each side. Kumo's preprocessing runs in double precision on the device,
which Apple's MPS devices do not support, so on an Apple GPU LAZY gives it
the features in single precision, as upstream does there. Before macOS 26.6.2,
MPS can get Kumo's network wrong without an error, so there
`device="auto"` runs Kumo Tabular on the CPU (see
{doc}`../guide/hardware`). LAZY draws the members' random sign flips and
column shuffles on a CPU, so a CPU and a GPU give the same ensemble for one
seed (see {doc}`../guide/reproducibility`). NVIDIA pretrained Kumo Tabular on tables of up to
60,000 rows, and LAZY warns above that size, since its accuracy on larger
contexts has not been measured.

## Differentiable forward pass

Kumo Tabular has a differentiable forward pass, which the gradient methods of
{func}`lazy.interp.explain`, `explain_context` and the adaptive reducer use,
under its own recipe (`transforms="auto"`, the default) and its soft clip,
and under `transforms=("none",)`. So `LazyModel("kumo")` needs no change of
recipe for them. Upstream's recipe changes its tensors in place, which
autograd cannot follow, so LAZY fits it on the context at hand without
autograd, for its random draws and its fitted statistics, and makes each
member's features again in torch from the context and the queries, step by
step: the z-score and the clip at 100 standard deviations; the member's
transform, which is none, a Yeo-Johnson power transform, a robust scaling
soft-clipped at 3, or a Gaussian rank transform; the two-pass soft clip at 4
standard deviations; the sign flips, the column shuffle and the cap of 500
columns. Each fitted statistic (a power, a mean, a median, a bound, a rank
knot) takes upstream's value, with the gradient of the same statistic
computed on the graph, so each member's features equal upstream's bit for
bit, on tables with ties, an outlier, missing values, a constant column, one
or two rows, and more distinct values than the rank transform keeps knots
(8,192). A power's gradient comes from the implicit function theorem at the
maximum of its log-likelihood. A Gaussian rank is linear between two knots,
which are context values: the gradient of a query value's rank reaches the
query value and the two knots on either side of it. A context value that is
a knot moves with its knot, so its own rank is constant, with no gradient.
Rows of the context tied on a knot share its gradient equally: a tie is a
step of the rank, and no tied row is favoured. With more than 8,192 distinct
values in a column, the rank transform keeps 8,192 knots, and a context value
that is not one of them is ranked as a query value is, with a gradient. The
members' quantiles are trimmed and averaged as `predict` does, in the same
order. A column whose sum overflows float64 (values near $10^{308}$) has an
infinite mean, which would make every feature of it infinite or `NaN`: the
pass refuses it with a `ValueError`.

The features are made on the device the model was fitted on, in float64, as
upstream fitted its recipe there: a sum rounds by the order of its terms,
which differs between devices, so the fitted statistics take upstream's
values, and the rank knots, which are the context's values, come from the
same kernels. An Apple GPU has no float64, and upstream runs its recipe there
in float32, which the pass, in float64, would not reproduce; on MPS the pass
takes `transforms=("none",)` and `outlier_threshold=None` only, and makes the
features on the CPU from its own float64 z-scores.

On a CPU, with the small size, 8 members and 100 context rows of 3 columns,
the pass's quantiles equal those of `predict` bit for bit, with and without
the key/value cache, with a constant context, and with missing values in
the context and the queries; their means differ by at most
$9\times 10^{-16}$ (commit f765cd2 with this change, torch 2.14.0, an AMD
Ryzen 7 9800X3D, 4 threads). A missing value has a gradient of 0, and the
other values finite ones. The pass runs the members one at a time, and the
backward pass runs each member again rather than keep its activations, so
its memory hardly grows with `n_estimators`: on the same CPU, with 2,000
context and 200 query rows of 8 columns, the backward pass of the
log-likelihood peaked 1.8 GiB above the loaded model with 1 member and
2.1 GiB with 8, against 13.2 GiB with 8 members kept on the graph. The
gradients are the same bit for bit either way. Upstream chooses no path by
the free memory inside the network: its chunks of the preprocessing hold one
chunk while gradients are on, and its attention chunks a batch by the
device's total memory, on CUDA only, which the second run of a member reads
the same. A constant context goes into upstream's cache without autograd, as
at fit, and each member reads its queries against its own part of the cache,
on the device. On an NVIDIA RTX 5080 (CUDA, torch 2.14.0), with 8 members, 200 or 1,000
context rows of 8 columns and 100 queries, and float16 autocast off, the
pass's quantiles equal those of `predict` bit for bit, with and without the
cache and with a constant context. Under float16 autocast, the default, the
means differ by about $10^{-3}$ of the target's standard deviation, as much
as under `transforms=("none",)` and without gradients, so the gap is the
network's under autocast rather than the recipe's. The categorical columns have no pass: fit them as numbers, or
leave them out.
