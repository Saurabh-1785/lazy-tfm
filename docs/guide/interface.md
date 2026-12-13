# One interface for every model

Every model in LAZY is reached through the same estimator, takes the same
parameters with the same defaults, and accepts the same kinds of input. This
page describes that shared interface and how each model implements it.

<!-- The table is written by docs/conf.py from lazy.CHECKPOINTS and the
registry: see the "Tables of the models" section there. -->

```{include} _backends.md
```

`LazyModel("tabpfn", ...)` and the concrete classes
({class}`~lazy.models.tabpfn.TabPFNBarDistribution`,
{class}`~lazy.models.limix.LimiXBarDistribution`,
{class}`~lazy.models.tabicl.TabICLQuantile`,
{class}`~lazy.models.tabfm.TabFMHistogram`,
{class}`~lazy.models.kumo.KumoQuantile`,
{class}`~lazy.models.causilo.CausiloQuantile`,
{class}`~lazy.models.seldon.SeldonQuantile`) are the same models. The table
below gives what each shared parameter means, and each class page gives what
it does on that model and the model's own parameters. We recommend
`LazyModel` when the backend is a configuration value, as in a benchmark
loop. All backends write onto any requested {class}`~lazy.grid.Grid`, and
each has a native grid on which it answers by default (see
{doc}`distributions`).

## Shared parameters and defaults

Every backend takes the same parameters, with the same defaults and the same
meaning. Where a model has a setting of its own, the parameter is translated to
it, and where it does not, LAZY builds the feature around the model. Every
upstream setting that changes a prediction is either driven by one of these
parameters or pinned by LAZY, so neither a model's own default nor an upgrade
of its package can change an answer without the user knowing. Only `version`
differs between backends, because the checkpoints do.

| Parameter             | Meaning                                                                                                                              | Default   |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | --------- |
| `n_estimators`        | Ensemble members; exactly this many are planned, and the cost scales linearly with them (TabICL runs identical members once).        | `8`       |
| `transforms`          | Per-member feature transforms: `"auto"`, a recipe name, a transform name or a sequence of them (below). `"auto"` is the model's own recipe, written out by LAZY for each version rather than read from the installed package. An explicit value turns the recipe's extras off, and features are clipped only if `outlier_threshold` is a number; each class page lists what its model still does whatever the recipe. | `"auto"`  |
| `feature_shuffle`     | Each member sees the feature columns in a different order.                                                                           | `True`    |
| `max_features`        | Feature columns per member, each member drawing its own subset: an int is a count, a float a fraction in (0, 1], `None` all columns. | `None`    |
| `bag_size`            | Context rows per member: an int is a count (`1` is one row), a float a fraction in (0, 1] (`1.0` is all rows), `None` all rows.      | `None`    |
| `kv_cache`            | Process the context once and reuse it for every query chunk; `False` processes it again for each chunk. Worth its memory when there are many more queries than context rows. | `True`    |
| `y_grid`              | Default output grid: a {class}`~lazy.grid.Grid`, an array of bin centers, `"native"`, or `None` for the native grid.                 | `None`    |
| `categorical_features` | Which columns are categorical: `"from_dtype"` for pandas' `category` columns that are not ordered, `None` for none, or column names, positions or a boolean mask. | `"from_dtype"` |
| `random_state`        | The ensemble's seed; `None` draws one at `fit` and records it as `random_state_` and in `provenance_`.                               | `0`       |
| `chunk_size`          | Query rows per forward pass, to bound memory; `0` for one pass. A row's answer does not depend on the other rows in its chunk, beyond float rounding. | `8192`    |
| `softmax_temperature` | Divides the output logits, so lower sharpens and higher broadens; `"auto"` is the checkpoint's calibrated value, and a positive number overrides it. A model without a softmax accepts only `"auto"`. | `"auto"`  |
| `mixed_precision`     | The model's reduced-precision path on CUDA, where chunked and cached answers then agree to that precision's rounding; float32 otherwise. | `True`    |
| `outlier_threshold`   | Soft-clip each feature at this many standard deviations of the context (below). `"auto"` is the model's own clip under `transforms="auto"` and no clip under an explicit value; `None` is no clip. | `"auto"`  |
| `device`              | `"auto"` (CUDA, then MPS, if available), `"cuda"`, `"cuda:1"`, `"mps"`, `"cpu"`, or a `torch.device`.                        | `"auto"`  |
| `progress`            | A progress bar, over the query rows (TabFM: over its in-context stages): `"auto"` shows it on a terminal or in a notebook, `True` always, `False` never. | `"auto"`  |
| `verbose`             | Print log messages to stdout.                                                                                                        | `False`   |
| `version`             | Which pinned checkpoint (see {func}`lazy.list_versions`); `provenance_` records which one answered.                                  | per model |

The `softmax_temperature`, `mixed_precision` and `outlier_threshold` actually
used are recorded in `provenance_`, together with the rest of the recipe (see
{doc}`reproducibility`). A model sets its precision itself: it fits and
predicts outside any `torch.autocast` that the caller opened, so its
distributions are the same inside one and outside it. So do the encoders and
the `Tabularizer` before it in a pipeline, the adaptive reducer's training
included. Only the differentiable `forward` passes run under the caller's
autocast. A column is categorical only when
`categorical_features` marks it, so no model guesses that a column with few
distinct values is a category.
{doc}`scaling` describes `kv_cache`, `chunk_size` and `bag_size`, which affect
the cost of a prediction.

## How LAZY scaffolds what a model lacks

The table below shows how each model provides these parameters;
"scaffolded" means that LAZY builds the feature itself.

| Parameter             | TabPFN                                   | LimiX-2                                   | TabICL                                | TabFM                                     | Kumo Tabular                       | Causilo                            | Seldon |
| --------------------- | ---------------------------------------- | ----------------------------------------- | ------------------------------------- | ----------------------------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- |
| `kv_cache`            | its fit-time cache, at full precision    | ported                                    | its key/value cache                   | its streaming prefill/decode              | its fitted context cache           | its key/value cache                | its encoded-context cache |
| `feature_shuffle`     | `FEATURE_SHIFT_METHOD="shuffle"`         | its column shuffler                       | Latin-square shuffles                 | `feat_shuffle_method="random"`            | Latin-square shuffles              | none to switch: see its page       | Latin-square shuffles |
| `transforms`          | `none` native, the rest scaffolded       | `none`, `quantile_uniform` native         | `none` native, the rest scaffolded    | `none`, `power` native                    | `none` native, the rest scaffolded | `none` native, the rest scaffolded | `none` native, the rest scaffolded |
| `max_features`        | scaffolded: one regressor per subset     | scaffolded: one member per subset, shuffled by its shuffler | scaffolded: one regressor per subset | scaffolded: one member per subset | scaffolded: one member per subset | scaffolded: one member per subset  | scaffolded: one member per subset |
| `bag_size`            | scaffolded: one regressor per bag        | scaffolded: one member per bag            | scaffolded: one regressor per bag     | its members, given `lazy`'s bags          | scaffolded: one member per bag     | scaffolded: one member per bag     | scaffolded: one member per bag |
| `softmax_temperature` | its own; `"auto"` 0.9, v3.5 and fast 1.0 | its own; `"auto"` 0.9                     | no softmax: only `"auto"`             | its own; `"auto"` 0.9                     | no softmax: only `"auto"`          | no softmax: only `"auto"`          | no softmax: only `"auto"` |
| `mixed_precision`     | float16 autocast                         | float16 autocast                          | `use_amp=True`                        | bfloat16 weights                          | float16 autocast                   | float16 autocast, always on CUDA   | float16 autocast |
| `outlier_threshold`   | `OUTLIER_REMOVAL_STD`                    | scaffolded (`lazy`'s clip)                | its `outlier_threshold`               | its `outlier_threshold`                   | its two-pass soft clip             | scaffolded (`lazy`'s clip)         | scaffolded (`lazy`'s clip) |
| members combined      | averaged buckets / mixture               | averaged buckets / mixture                | weighted average of quantiles         | logits averaged; dithers and groups mixed | 20% trimmed mean of quantiles      | 1.5: 25% trimmed mean of quantiles; 1.0: mean | 20% trimmed mean of quantiles, clamped near the targets' range |

This contract is enforced: {func}`lazy.models.registry.register` refuses a
backend that lacks any of these parameters or their shared defaults. A new
model joins by subclassing {class}`~lazy.models.ContextEnsembleEstimator`.

## Ensembling and feature shuffling

Each model is run as an ensemble of `n_estimators` members, and exactly that
many run on every model, including where a model's own default is a
different count, except where Causilo 1.5 has fewer distinct members to run
({doc}`../models/causilo`). The members differ in their feature transform, taken from
`transforms` in round-robin order, and with `feature_shuffle=True` each also
sees the feature columns in a different order. Their answers are combined as in
the last row of the table above. With `bag_size` set, each member also sees its
own random subset of the context (below, and {doc}`scaling`).

## Bagging

With `bag_size` set, each member sees its own random subset of the context
rows, and LAZY draws these subsets for every model. The rows are drawn without
replacement within a member and independently across members, from one
generator seeded with `random_state`. Therefore, member `i` sees the same
rows whichever model runs it, TabFM included, which would otherwise draw rows
of its own. On TabFM the
member's coarse classifier sees its bag, and its classifier for coarse bin `j`
sees the rows of its bag that fall in that bin.

Everything a member fits on the context is fitted on its own bag: a scaffolded
transform, the outlier clip and the standardization of the target, along with
each model's own preprocessing. TabICL, LimiX-2 and Kumo Tabular run each
bagged member as a model of its own, and so does TabPFN, because its own row subsampling would
standardize the target and place the buckets using the whole context. TabFM
keeps the members of its own transforms (`none` and `power`) in one
classifier, where they keep their column orders, class shifts and averaged
logits, and refits each member's standardization, norm method and clip on that
member's rows. A member with a scaffolded transform is a model of its own on
every backend. Since each member of TabPFN and LimiX-2 places its buckets from
its own targets, their native grid under bagging is the union of every
member's buckets, with up to `n_estimators` times as many bins as an unbagged
one, so we recommend passing `y_grid` for a large query set. Two things are
taken from the whole context rather than from a bag: TabFM's equal-mass bins
and their number, so that its members answer over the same classes (a
constructor grid whose bins TabFM takes gives every member those bins), and
the range of the native grids of TabICL and Kumo Tabular, which span every
context target. Kumo Tabular's trimmed mean is also taken over every member of
the ensemble, so that a bagged ensemble is combined in the same way as one
whose members share the context. Each
member is also seeded on its own (see {doc}`reproducibility`).

## Transforms

`transforms` names what each member does to the features before the model sees
them, and the members take the names in round-robin order.

| Name               | Transform                                                     |
| ------------------ | ------------------------------------------------------------- |
| `none`             | no transform                                                  |
| `power`            | Yeo-Johnson power transform, standardized                     |
| `quantile`         | quantile transform to a normal distribution                   |
| `quantile_uniform` | quantile transform to a uniform distribution                  |
| `quantile_rtdl`    | RTDL's quantile transform (normal, with a little noise)       |
| `robust`           | median and interquartile-range scaling                        |
| `…+original`       | the transformed columns *and* the originals                   |

A name means the same transform on every model. A model runs it natively only
where its own implementation is this one, and otherwise LAZY applies it,
fitted on the context rows, before the model sees the features.

`"auto"` (the default) is each model's own tuned recipe, which we write out in
LAZY for every version rather than read from the installed package, so
upgrading TabPFN or TabICL cannot change what it runs. It includes each
model's extras: TabPFN's fingerprint feature, SVD components, target
transforms, polynomial features (v2.6) and 12-sigma clip (v3.5); TabICL's and
TabFM's 4-sigma clip; LimiX-2's eight pipelines, half of them
quantile-uniform with the originals and SVD components and half power; and
Kumo Tabular's four transforms in turn (none, a power transform, a robust
scaling with a soft clip at 3, and a Gaussian rank transform), its 4-sigma clip
and its trimmed mean, which drops the highest and lowest 20% of the members at
every quantile level; and Seldon's recipe, the same as Kumo Tabular's but for
the random order of categories in half of its members, with the same trimmed
mean and a clamp of the quantiles near the context targets' range.

Any explicit value is all the model sees. Those extras are turned off (on
Kumo Tabular, the members' quantiles are then averaged without the trim; Seldon
keeps its trim, its clamp and its 4-sigma clip), and
outlier clipping runs only if `outlier_threshold` asks for it, which leaves
each model's unavoidable input handling, listed in the table below. Since
TabICL, TabFM, Kumo Tabular and Seldon z-score whatever they are given, an affine
transform such as `robust` changes nothing on them.

| Model   | Runs whatever the recipe                                                                                  |
| ------- | --------------------------------------------------------------------------------------------------------- |
| TabPFN  | drops constant columns; standardizes inside the network                                                   |
| LimiX-2 | drops constant and all-missing columns; fills missing values and standardizes inside the network; standardizes the target for its buckets |
| TabICL  | fills missing values with the context mean; drops constant columns; z-scores, clipped at ±100; standardizes the target |
| TabFM   | fills missing values with the context mean; drops constant columns; z-scores, clipped at ±100              |
| Kumo Tabular | passes missing values to the network, which embeds them; drops constant columns; z-scores, clipped at ±100; flips the sign of a random half of the columns and of the target for each member; keeps at most 500 columns; standardizes the target |
| Causilo | passes missing values to the network, which embeds them; drops constant columns; standardizes the target; in 1.5, flips the sign of the columns and of the target per member, standardizes each column and compresses it with an arcsinh beyond ±4 |
| Seldon  | passes missing values to the network, which embeds them; drops constant columns; z-scores, clipped at ±100, and clips at ±4 after the transform; flips the sign of a random half of the columns and of the target for each member; keeps at most 500 columns; standardizes the target |

`"limix"` is LimiX-2's two pipelines written in the shared vocabulary,
`("quantile_uniform+original", "power")`, and it can be used on any model. It
lacks the SVD components of LimiX-2's own quantile pipeline, so on LimiX-2 it
differs from `"auto"`.

## Outlier clipping

`outlier_threshold` controls one clip, the two-pass soft clip that TabPFN,
TabICL, TabFM and Kumo Tabular share. The bounds are placed at the mean plus and minus that
many standard deviations of the context, and then recomputed without the
values beyond the first bounds. A value past a bound is pulled back to the
bound plus the logarithm of its magnitude, so extreme values keep their order
but lose their leverage. Under `transforms="auto"`, `"auto"` is the model's
own clip (4 on TabICL, TabFM and Kumo Tabular, 12 on TabPFN-3.5, none on the
others), and
under an explicit recipe it means no clip. A number clips at that many
standard deviations on every model (LimiX-2 has no clip of its own, so LAZY
applies it there), and `None` turns clipping off everywhere.

## Input data

The features can be given in the forms that scikit-learn users expect:
a NumPy array, a structured or record array, a pandas DataFrame, an astropy
`Table` or `QTable` (whose quantities give their values), or anything with a
`to_pandas()` method. When the input has column names, they are recorded as
`feature_names_in_` and checked at prediction time. Every name must be a
string: a mix of strings and other types raises `TypeError`, as in
scikit-learn. The same columns in a different order are reordered, while an
unnamed table meeting a named fit, or the reverse, is used by position with a
warning.

Missing values are marked with `NaN`; the masked entries of an astropy
table or masked array also become `NaN`. Each model handles them in its own
way: TabPFN and LimiX add missing-value indicators, TabICL and TabFM impute
them inside their preprocessing, and Kumo Tabular passes them to its network,
which embeds them itself.

A categorical column reaches the model as the codes of its categories, 0 to
k - 1, where its categories are those the context holds, in the order of its
pandas type, or sorted for a column marked another way. A missing value, or a
category that the context did not hold, is missing. A model that encodes
categories itself (TabPFN, Kumo Tabular) is told which columns they are;
TabICL, TabFM and LimiX-2 read the codes as numbers (see
[Categorical columns](limits.md#categorical-columns)). A column of pandas'
ordered `category` type, such as a quality from poor to good, is not
categorical unless marked: its codes reach every model as numbers, in the
order of its categories. Infinities, complex
values, sparse matrices and columns that are neither numeric nor categorical,
such as text, are rejected; a column of text goes through
{class}`~lazy.Tabularizer` (see {doc}`encoders`). An array or list of
strings (`str` or `bytes` dtype) that hold numbers raises `ValueError`, as in
scikit-learn, which accepts a DataFrame column or an object array of such
strings. The target is one finite, real value per row, validated as scikit-learn validates a regressor's target: a column
vector of shape `(n_samples, 1)` is flattened with a
`sklearn.exceptions.DataConversionWarning`, and a target with more columns
raises `ValueError`.

## scikit-learn compatibility

Every model is a scikit-learn regressor. {doc}`scikit_learn` describes how it
differs from a usual one, and what each scikit-learn tool does with it.
