# Seldon

```{warning}
Seldon is supported on an experimental basis, and the `all` extra leaves it
out, for two reasons. Its weights are gated on Hugging Face: before the first
download, accept Neuralk's license on the model's page while logged in, then
log in on your machine with `hf auth login` or set the environment variable
`HF_TOKEN`. And its package, `neuralk-oss`, requires
`structured-data-models==0.2.1` and `pandas<3`, which the `kumo` extra
excludes, so Seldon and Kumo Tabular cannot share an environment.
```

Seldon, from Neuralk-AI, is a tabular foundation model used in context. For
regression it predicts 999 quantiles of the target, at levels 0.001 to 0.999,
from which LAZY builds the distribution. It has two sizes, which LAZY loads
as versions `seldon` (the default, 215 million parameters) and `seldon-mini`
(28 million parameters). The code of the `neuralk-oss` package is under
Apache-2.0. The weights of each size have their own license:

- **Seldon** is under the Seldon Research and Evaluation License: only
  non-commercial research and internal evaluation, with no commercial use of
  the model or its outputs. The outputs may not train or improve another
  model. A research publication goes to Neuralk 15 days before it appears,
  and other public statements about the model need its written consent.
- **Seldon-Mini** is under the Seldon Model License Agreement: use for your
  own internal purposes, commercial ones included, but not as a service to
  others. The outputs may not train a competing model, and publicity,
  benchmarks included, needs Neuralk's prior written consent.

```python
model = lazy.LazyModel("seldon")                         # Seldon
model = lazy.LazyModel("seldon", version="seldon-mini")  # on a CPU
```

**Code:** [Neuralk-AI/neuralk_oss](https://github.com/Neuralk-AI/neuralk_oss).
**Weights:** [Neuralk-AI/seldon](https://huggingface.co/Neuralk-AI/seldon) and
[Neuralk-AI/seldon-mini](https://huggingface.co/Neuralk-AI/seldon-mini), each
under its license above.

## Installation

The extra installs the `neuralk-oss` package from PyPI:

```console
pip install "lazy-tfm[seldon]"
```

LAZY was validated on release 0.4.0, the extra's lowest version. The
weights are pinned at the latest revision of each repository; later
revisions change only the model card.

## Defaults

The table lists the creators' defaults in the regressor configurations that
`neuralk-oss` ships, next to LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Model version | `seldon` | `version="seldon"` |
| Ensemble members | 4 | `n_estimators=8` |
| Feature preprocessing | each column standardized and clipped at 100 standard deviations; the members take in turn none, a Yeo-Johnson power transform, a robust scaling soft-clipped at 3, and Gaussian ranks, each clipped at 4 standard deviations; each member flips the sign of a random half of the columns | the same (`transforms="auto"`) |
| Feature shuffling | a Latin-square column order per member | the same (`feature_shuffle=True`) |
| Softmax temperature | none (the output is quantiles) | none (`softmax_temperature="auto"`) |
| Outlier clipping | the clips above | the same (`outlier_threshold="auto"`) |
| Combining the members | mean of the sorted quantiles, dropping a fifth of the members at each end of every level, clamped to the context targets' range widened by a tenth of it on each side | the same |
| Categorical columns | encoded by value; the second half of the members read each column's categories in a random order; a count column for a column of at least 50 categories | the same, for the columns `categorical_features` marks (pandas `category` columns by default) |
| Key/value cache | on, up to 8 GiB | on (`kv_cache=True`) |
| Mixed precision | float16 autocast on a CUDA GPU | the same (`mixed_precision=True`) |
| Random seed | 0 | `random_state=0` |
| Row subsampling | 200,000 rows per member, above that | none (`bag_size=None`) |

## Built-in standardizations

Seldon standardizes the target on the context and flips its sign for half of
the members, at random, and maps the predicted quantiles back to the
original units. It drops the columns that are constant in the context, and
passes missing values to the network, which embeds them. LAZY keeps all of
these.

## Where LAZY differs

LAZY runs each group of members as one fitted `neuralk_oss.SeldonICL`, the
model behind upstream's `SeldonRegressor`, with every setting pinned instead
of left to the installed package. It loads the network once from the pinned
checkpoint, for every model that runs on the same device. It hands every
context row to every member, where upstream would sample 200,000 rows per
member from a larger context. It gives Seldon the type of every column, where
upstream would read a numeric column of few distinct values as categorical.
It standardizes the target in double precision, and maps the quantiles back
in double precision.

Upstream draws the members' sign flips, column orders and category orders on
the data's device, and a CUDA generator draws another stream than a CPU one
for the same seed. LAZY draws them on a CPU generator and moves them to the
device, so a seed gives the same members on every device. Under an explicit
`transforms`, only `none` is Seldon's own, LAZY applies the others, and the
rest of the recipe stays. A bagged member, or one with a subset of the
columns (`max_features`), runs as an ensemble of one, with its own
standardization and clamp, and LAZY permutes its columns when
`feature_shuffle=True`. The groups are combined by a mean of their quantile
functions, weighted by their members.

We hand Seldon a categorical column as a pandas categorical of LAZY's codes,
so that its ordering of the categories by value follows the order of
`categories_`, and a category unseen in the context reaches it as a missing
value. Upstream preprocesses the features in float64 on the device, which an
Apple GPU lacks, so `device="mps"` is refused and `device="auto"` runs on the
CPU there. A pickle leaves out each fitted `SeldonICL`, which holds the
network, and the first prediction fits it again from the context it keeps,
to the same answer.

We compared our quantiles with those of `SeldonRegressor` for the `seldon`
version, with 500 context and 100 query rows, 5% of the values missing
(neuralk-oss 0.4.0, torch 2.14.0, an NVIDIA GB10 and its 20-core Arm CPU).
On the CPU, with 4 members, they differ by up to $4\times 10^{-6}$ of a row's
spread from the 0.001 to the 0.999 quantile, and by $5\times 10^{-6}$ with 8
members and a categorical column; the difference is the precision of the
target's standardization. On the GPU in float32 they differ by
$3\times 10^{-6}$, and in float16 by up to $3\times 10^{-3}$, about as much as
float16 moves either one from float32. On the CPU, a query predicted on its
own differs from one predicted with 99 others by $2\times 10^{-6}$ of the
spread; on the GPU, by $2\times 10^{-6}$ in float32 and $10^{-3}$ in float16.
The cached and uncached quantiles agree bit for bit. The `seldon-mini`
version was not compared, since its weights could not be downloaded for the
comparison.

The distribution itself is the piecewise-linear cumulative distribution
through the 999 quantiles, with the 0.1% of probability beyond each outermost
quantile spread evenly over one quantile spacing past it. Its native grid is
1,500 equal bins over the range of the context targets, padded by 25% on each
side.
