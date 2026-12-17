# Changelog

All notable changes to `lazy-tfm` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/). Until 1.0, a minor release may
change the API.

## [Unreleased]

### Changed

- `lazy.Tabularizer` with default `statistics=True` now adds summary
  statistics blocks for both `"image"` and `"spectrum"` columns
  ([#765](https://github.com/biprateep/lazy-tfm/issues/765)). Columns already
  using `"image_statistics"` or `"spectrum_statistics"` receive no duplicate
  block.
- Renamed `lazy.time.Spectrum` to `lazy.time.PowerSpectrum` (`"time_power_spectrum"`)
  to avoid naming conflicts with the new `lazy.spectrum` modality
  ([#763](https://github.com/biprateep/lazy-tfm/issues/763)). Both
  `lazy.time.Spectrum` and `"time_spectrum"` remain as deprecated aliases that
  emit `FutureWarning`.
- `interp.explain` with `method="gradient"` or `"integrated_gradients"` now
  evaluates item encoders and backpropagates table-to-input VJPs in small
  micro-batches (`4` points when any item leaf has rank at least 3, such as
  images or token embeddings, and `8` for rank-2 1D sequence leaves) rather
  than holding every path point's encoder graph in memory at once, preventing GPU
  OOMs on multi-band images while preserving exact smoothed ranks across all
  path points.
- Clarified the non-numeric remainder `ValueError` during gradient explanations
  to distinguish pass-through remainders from discrete `categorical_encoder`
  columns and to suggest valid `at=`, `n_columns=`, or dense `remainder=`
  remedies.
- `plotting.plot_row` wraps and shortens missing item-attribution subtitles so
  adjacent panels no longer overlap, names gradient barriers instead of
  suggesting `"use a gradient method"` when already using a gradient method,
  and compacts linear horizontal bar ticks on `plot_row` and `plot_buildup`
  sidebars via `MaxNLocator(nbins=2, min_n_ticks=2)` and scientific offsets.
- `Network.fit` preserves the fitted encoder when a refit fails.

### Added

- Added a `layer` parameter to `lazy.image.Pretrained` (`"last"` by default,
  `"mid"` for the middle block, and `"concat_mid_last"` to join both)
  ([#765](https://github.com/biprateep/lazy-tfm/issues/765)).
- Added `pooling` (`"mean"` by default, or `"spatial"` with `n_bins=16` and
  `n_groups=64`) to `lazy.time.Pretrained`
  ([#765](https://github.com/biprateep/lazy-tfm/issues/765)).
- Added `statistics="all"` to `lazy.Tabularizer` to enable default statistics
  blocks across all registered modalities
  ([#765](https://github.com/biprateep/lazy-tfm/issues/765)).
- Added the `lazy.spectrum` modality (`MODALITIES`, `lazy.encoders.Network`, and
  plotting cards/sparklines using Rose `#bf5887`)
  ([#763](https://github.com/biprateep/lazy-tfm/issues/763)). It includes
  `lazy.spectrum.Statistics` (`"spectrum_statistics"`, 60 default features
  for coverage, moments, continuum trend, regional bins, and peaks/troughs) and
  differentiable `lazy.spectrum.Pretrained` (`"spectrum_pretrained"`, default
  `"spectrum"`), which runs `moment-1-small` and `mantis-v2` directly in
  PyTorch from pinned `safetensors` weights with `pooling="spatial"` or
  `"mean"`. Added `"safetensors>=0.4.3"` to the `encoders` extra with no new
  wrapper packages.
- All 38 TabArena classification tasks and all 40 MulTaBench
  classification datasets are now registered in `load_dataset`
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)). `Dataset.task`
  and a new `"task"` column on `list_datasets()` identify `"regression"` vs
  `"classification"`, and all classification datasets return unordered
  `pandas.Categorical` targets so `task="auto"` classifies with no warning.
- TabPFN `v2`, `v2.5`, `v2.6` and `v3` now classify through upstream
  `TabPFNClassifier` using their pinned classifier checkpoints
  (`tabpfn:v2:classifier` under Apache-2.0 with attribution, and
  `tabpfn:v2.5:classifier`, `tabpfn:v2.6:classifier`, `tabpfn:v3:classifier`
  under Prior Labs non-commercial licenses), fetched automatically beside each
  version's regressor by `lazy download`
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)). `max_classes`
  is confirmed from every checkpoint (`10` for `v2` to `v2.6`, `160` for `v3`,
  `v3.5` and `v3.5-fast`), leaving `unconfirmed_classes` empty; all four
  versions run their classifier checkpoint preprocessors, `softmax_temperature`
  (0.9), and classifier soft clip (`12.0` for `v2`, `v2.5` and `v3`, none for
  `v2.6`), support `transforms=("none",)` differentiable classification passes
  and opt-in `class_extension="ecoc"`, and leave regression predictions
  unchanged.
- `Tabularizer` takes `noise_floor`, `False` by default. With
  `noise_floor=True`, each embedding of a column of items that shares the
  budget and is reduced by `"pca"` keeps only the principal components whose
  eigenvalue on its standardized columns exceeds the Marchenko-Pastur edge
  $(1 + \sqrt{m / (n - 1)})^2$ of its $m$ columns that vary and $n$ rows,
  and always its first; the columns it leaves go to the other sources that
  share the budget, so a narrow table selected by `"corr"` is no longer cut
  for a wide embedding's noise. The table under any `table`, the blocks of
  statistics, a source with a budget of its own, `"pls"` and `"random"` are
  ranked as without it, and sources that fit in the budget pass whole.
  `noise_floor_` gives each embedding it cut, with the number of components
  above its edge and the edge; a budget that the floor alone leaves short
  does not warn. With it off, the output is unchanged
  ([#696](https://github.com/biprateep/lazy-tfm/issues/696)).
- `image.Pretrained` reads an image of any number of bands. An image of 3
  bands is read as RGB, as before; an image of any other number, such as a
  cutout of 4 or 5 bands of fluxes, has each band embedded alone, as a grey
  image, and its embeddings joined in band order: `n_bands` times the
  network's columns, named `band0_0` onwards, and one column per band for
  each appended statistic. A grey image, of one band, is so read as before,
  to the bit, without warning. `bands="auto"`, the default, warns, once per
  call of `transform`, when an image has neither one nor three bands;
  `bands="each"` embeds every band alone, 1 and 3 included, and `bands="rgb"`
  refuses an image of any other number than 3. Each band embedded alone has
  its own gradient. Every image of a column gives one number of columns.
  `bands` enters the cache's key but at `"auto"`, so the caches filed before stay valid, and an
  `image.Pretrained` pickled before `bands` existed loads with `"auto"`.
  Beside a Tabularizer's block of statistics, the columns that join the
  block are one per band
  ([#697](https://github.com/biprateep/lazy-tfm/issues/697)).
- `encoders.Network` takes `missing`. With `"interpolate"`, the default, a
  value of a series that is not finite is a gap that the module reads filled
  linearly between the nearest finite values before and after it in its
  channel, an end holding the nearest finite value, as `numpy.interp` fills
  it; `fit`, a trainer such as `Supervised`, and the gradient read the
  filled series, and a filled value's attribution goes to its finite
  neighbours. At `"interpolate"`, a series of which a channel has no finite
  value, such as a light curve with no observation in one passband, is a
  missing item, with a row of `NaN`, since nothing fills that channel;
  `fit` and its training pass over it, and `transform` warns once of how
  many it found. `"refuse"` raises the error that every gap raised before.
  An image must still have finite pixels. `missing` enters the cache's key
  but at `"interpolate"`, and a `Network` pickled before `missing` existed
  loads with `"interpolate"`
  ([#700](https://github.com/biprateep/lazy-tfm/issues/700)).
- The `encoders` extra installs torchvision (`>=0.24.1`, built for torch
  2.9.1), which transformers' image networks import. A torchvision built
  for another torch, which transformers reported only as `Could not import
  module 'CLIPVisionModelWithProjection'`, now makes `image.Pretrained`
  raise an `ImportError` that names the installed torchvision and torch
  and says to install the torchvision built for that torch; the
  installation page lists the pairs
  ([#698](https://github.com/biprateep/lazy-tfm/issues/698)).
- Native classification, its shared layer
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)). Every model
  takes `task="auto"`, which reads a target of strings, bytes, a pandas
  categorical or an `object` array of labels as classes (an ordered
  categorical as ordinal classes) and leaves numbers as numbers, warning
  when integers have at most 20 values in at least 20 times as many rows,
  and when strings or bytes all parse as finite numbers, which stay a
  regression on those numbers, as before;
  `"regression"` and `"classification"` decide. A classifier stores
  `classes_`, `n_classes_`, `ordered_` and `task_`; `predict` returns
  labels, `predict_proba` each class's probability in the order of
  `classes_`, `predict_log_proba` their logarithms, `predict_distribution` a
  `lazy.distributions.CategoricalDistribution` (mode, entropy, sampling
  from an explicit generator, credible sets, and for ordinal classes the
  CDF, quantiles and the randomized PIT), `predict_set(X, coverage)` each
  row's credible set, and `score` minus the class CDE loss (the Brier score
  less 1), whose `unseen="floor"` scores a label the context lacked as a
  class of probability 0. `lazy.LazyClassifier` is `LazyModel` with
  `task="classification"`, a scikit-learn classifier before it is fitted,
  so that `cross_val_score` splits it in stratified folds. `lazy.metrics`
  adds `class_cde_loss`, `brier_score`, `log_loss`,
  `ranked_probability_score`, `accuracy`, `balanced_accuracy`,
  `expected_calibration_error`, `per_object_class_scores` and
  `summarize_classes`, and `evaluate` and `density_scorer` score a
  classifier with them. Bags (`bag_size`) are stratified by class, a
  context of one class answers it with probability 1 and loads no weights,
  and every backend lists the classes each version takes in `max_classes`
  (TabPFN v3.5 160, the others 10) and its way past them in `many_classes`,
  so that a target with more fails before any weights load, naming the
  backends that take as many. `class_shuffle=True`, a new uniform
  parameter, lets each member permute the classes as the model's own
  classifier does. Until a backend's own classifier is added (see the
  next entry for the first), it raises `NotImplementedError` before
  loading on a target of classes, and regresses on a boolean one as
  before (see Changed).
  `lazy.testing` checks the class contract, and a `Checkpoint` records the
  `task` its weights serve.

- TabICL and TabPFN v3.5 classify
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)), each through
  its upstream classifier at upstream's recipe, so that `predict_proba`
  matches upstream's with the same members, seed and rows. TabICL v2
  averages its members' logits and takes a softmax at temperature 0.9
  (`softmax_temperature` sets it), shifts the classes cyclically per member,
  and past ten classes predicts with upstream's hierarchy, without the
  key/value cache; it loads the classifier's own checkpoint,
  `tabicl:v2:classifier` (BSD-3-Clause, 110 MB), which `lazy download
  tabicl` now fetches beside the regressor's and `lazy models` lists as
  `v2:classifier`. TabPFN v3.5 and v3.5-fast
  classify with the network they regress with, through its head of 160
  classes, averaging their members' probabilities and permuting the classes
  per member; their checkpoints now record `task="both"`. TabPFN v2 to v3
  still refuse classes before loading, and the error names the versions
  that classify. `load_dataset("plasticc_ddf_classes")`
  is PLAsTiCC's 32,926 Deep Drilling Field objects, galactic ones too, with
  their class, `true_target`, one of 18, as a label, and the default
  table's columns; it reads the table of `raw=True`. The encoder benchmark
  scores a dataset of classes with the log loss, the Brier score, the
  accuracy, the balanced accuracy, the ECE, the RPS of ordered classes and
  the number of classes, in new columns after the others with a `task`
  column, on stratified folds and cuts; a regression's rows are as before,
  with `task` set to `regression`.
- TabFM (`v1.0`, `v1.1`), Causilo (`v1.0`, `v1.5`), Kumo Tabular (`v1-small`,
  `v1-medium`, `v1-large`) and LimiX-2 (`v2`) classify
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)). TabFM and
  LimiX-2 reuse the checkpoints they already pin (`task="both"`), support up
  to 10 classes natively (refusing more before loading), divide logits by
  `softmax_temperature` (0.9 by default), and respect `class_shuffle`. Causilo
  and Kumo load separate classifier checkpoints (`causilo:v1.0:classifier`,
  `causilo:v1.5:classifier`, and `kumo:v1-{small,medium,large}:classifier`,
  each downloaded alongside the regressor by `lazy download`), keep regressor
  and classifier completion markers and in-memory networks under separate
  keys so neither overwrites the other, and extend past 10 classes via each
  package's upstream `ECOC` (recorded in `provenance_`). Causilo disables
  class permutations and still builds key/value caches when
  `class_shuffle=False`, Kumo disables `ShuffleCategories` and sets
  `trim_fraction=0.0` while drawing ECOC codebooks on the CPU generator, and
  LimiX-2 applies upstream's context-fitted `MinMaxScaler` over LAZY's
  8-member preprocessing block, matches upstream balanced class permutations,
  and caches sample attention inputs on the context for `kv_cache=True`. Only
  TabPFN v2 to v3 still refuse classes until their classifier checkpoints are
  pinned.
- Ordinal classification, classifier pools and pipelines, classifier
  interpretability, post-fit calibration, label-shift adaptation and
  split-conformal sets
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)):
  `CategoricalDistribution.interval` and `BaseDensityRegressor` ordinal
  methods (`predict(method="median")`, `predict_quantiles`,
  `predict_interval`, `predict_cdf`, seeded `predict_pit`);
  `LazyEnsembleModel` classification via `"geometric"` and `"linear"`
  simplex pooling (refusing `"quantile"`), member `task` propagation, and
  `LazyPipeline` classification support; `lazy.interp` and plotting support
  for classifiers across `"cde_loss"`, `"brier"`, `"log_loss"`, `"rps"`,
  `"p_true"`, and `"p:<label>"` on `"shapley"`, `"loco"`, `"permutation"`,
  `buildup`, and context `"loo"`; uniform `class_prior="context"` across all
  backends, wrappers and ensembles; and `lazy.calibration` with
  `CalibratedClassifier` (`from_fitted`, `calibrate` via `"temperature"`,
  `"bcts"` or `"vector"`, `adapt` via MLLS EM
  [#300](https://github.com/biprateep/lazy-tfm/issues/300), and LAC/APS
  split-conformal sets).
- Opt-in `class_extension="ecoc"` and the differentiable classification pass
  across LAZY ([#695](https://github.com/biprateep/lazy-tfm/issues/695)):
  - Every classifying backend accepts `class_extension="auto"|"ecoc"`; `"ecoc"`
    runs LAZY's shared base-`M` error-correcting output codes past
    `max_classes` (overriding upstream extensions when requested, recorded in
    `provenance_["lazy_ecoc"]`, and supporting `bag_size`, `class_prior`, and
    `predict_proba`).
  - `_forward_class_group` implemented across all six backends (`TabFM`,
    `TabPFN v3.5`, `TabICL v2`, `Causilo`, `Kumo`, `LimiX-2`) returning
    `TorchCategorical` (with `.ordered`, `.mixture`, `.rps`, `.reweighted`, and
    `-inf`-safe normalization when bagged/shuffled members lack a class).
    TabICL hierarchical classification (`> 10` classes), Causilo upstream ECOC
    (`> 10` classes), and `class_extension="ecoc"` (`> max_classes`) still
    raise `NotImplementedError` (`#695`) on gradient passes.
  - Graph-preserving linear and geometric class pooling in `lazy._paths` and
    outer `LazyModel` class delegation in `differentiable.density`;
    `"gradient"`, `"integrated_gradients"`, and
    `explain_context(method="gradient")` enabled for classifiers in
    `lazy.interp`; `LazyPipeline` `trains_through_model` and
    `AdaptiveReducer`/`Tabularizer` classifier training with stratified
    splits/episodes and `"log_loss"` / `"brier"` / ordinal `"rps"` objectives
    (`"auto"` resolves to `"log_loss"`); and direct class-target support with
    stratified holdouts in `encoders.Network` and `encoders.Supervised`.

- `load_dataset("plasticc_ddf", raw=True)` returns everything PLAsTiCC's two
  files hold, for all 32,926 objects of the Deep Drilling Fields, the 227
  galactic ones included: `object_id`, every column of the metadata, the
  class `true_target` and the other truth columns among them, and for each
  band the times, fluxes, flux errors and detection flags of its points, as
  `mjd_<band>`, `flux_<band>`, `flux_err_<band>` and `detected_bool_<band>`.
  The target `true_z` is `NaN` for a galactic object. The first raw load
  parses the files again and caches a second table, 280 MB; the default
  table is unchanged
  ([#688](https://github.com/biprateep/lazy-tfm/issues/688)).

- `Tabularizer` takes `table="keep"`, which reduces only the columns of items
  and passes the table unchanged: the embeddings alone share the `n_columns`
  columns, and the table's columns follow them as `remainder` gives them,
  named `remainder__<column>`, each keeping its type, so that the model reads
  a category as a category and a missing value as `NaN`, as it would without
  a Tabularizer. Every reducer takes it; an adaptive reducer's network then
  reads no column of the table, and the model reads the table beside the
  network's columns in training, so the table must be numeric.
  `table="reduce"` reduces the table with the embeddings, as before, and a
  Tabularizer pickled before `table` existed loads with it; the default is
  now `"corr"` (see Changed). A fit whose
  output would name two columns alike, such as a column of items
  `remainder` beside a table's column `pc0`, raises an error. The encoder
  benchmark takes `--table reduce keep`
  ([#670](https://github.com/biprateep/lazy-tfm/issues/670)).
- `lazy.Source` sets how a `Tabularizer` encodes, budgets, weights and
  reduces each source: a value of `columns` may be a `Source`, and `table` a
  `Source` or a shortcut, `"reduce"`, `"keep"`, `"pca"`, `"pls"`,
  `"random"`, `"corr"`, `"qr"` or `"leverage"`. A `Source`'s `method` is a
  projection, `"pca"`, `"pls"` or `"random"`, as `reducer` makes it, or a
  selection, which keeps some of the source's own columns raw, as
  `table="keep"` passes them: `"corr"` by the log p-value of each column's
  association with the targets' ranks, smallest first (Spearman's t test of
  n - 2 degrees of freedom for a number, the Kruskal-Wallis test,
  `chi2.logsf(H, g - 1)`, for a category of the table; ties in the
  columns' order, a constant column last), `"qr"` by a column-pivoted QR,
  ties in the columns' order, and `"leverage"` by rank-k leverage, which
  read a category of the table as one unit of its values less one
  dimensions;
  `None` takes `reducer`. Its `columns` is `"share"`, the default, a
  positive integer (a numpy one too), a budget of its own within
  `n_columns`, or `None`, which passes the source unchanged outside
  `n_columns`; `table="keep"` is `Source(columns=None)`. Its `weight`
  replaces the source's entry of `weights`, which keeps its values, and is
  refused beside a budget of its own. Its `statistics` gives a column a
  block of statistics, as below. The budget is
  allocated as before, and a selected source keeps as many columns as its
  share; one whose share covers its columns passes whole, and the columns
  it does not use go to the sources still sharing, ranked again until no
  selected source covers its columns. Sources that share by one method
  rank by its score, as before; by several, a selection counting as
  `"pca"`, by the principal components' variance, each share then cut by
  its own method, with a warning when `"pls"` leaves part of one unused. A
  selected table encodes none of its columns at `transform`. A source of
  `"corr"` fitted without targets, by a `fit` outside a pipeline, is
  reduced by `"pca"` instead, with a warning. A module as `reducer` refuses
  every source's method and budget but the table's `columns=None`;
  `reducer="mlp"` takes them for the default it must beat
  ([#678](https://github.com/biprateep/lazy-tfm/issues/678)). `methods_` gives
  each source's method and number of columns, and `selected_` the columns
  that each selection keeps. Every setting of a bare encoder, and every
  shortcut that names `reducer`, gives the same output as before. The
  encoder benchmark's `--table` takes every shortcut, and the names of an
  earlier prototype, `select`, `select_leverage` and `select_target`, as
  `qr`, `leverage` and `corr`
  ([#677](https://github.com/biprateep/lazy-tfm/issues/677)).
- A column of items can have a block of statistics of its items beside its
  embedding, a source of its own: `Source(statistics=...)` takes `False`,
  `True` (the modality's `Statistics` encoder, an image's with the
  column's number of channels), an encoder or its name, or a `Source` of
  the block with its own encoder, method, budget and weight, and
  `Tabularizer(statistics=...)` sets the block of every column of images
  whose `Source` sets none. `False` gives the same output as before, to
  the bit, and a Tabularizer pickled before `statistics` existed loads with
  it; the default is now `True` (see Changed). `Source(statistics=...)` now
  defaults to `None`, which takes the Tabularizer's setting, rather than
  `False`: a `Source` pickled before this change still holds `False`, and
  so opts its column out of a Tabularizer's `statistics=True`. The block
  reads the column's items after its augmentations, once for both
  encoders; a block that names no encoder files its statistics on disk
  when its column's encoder files its embeddings, as `image.Pretrained`
  does by default, so a second fit reads no raw item again
  ([#683](https://github.com/biprateep/lazy-tfm/issues/683)). It is
  reduced as any source: its method is its `Source`'s, else `reducer`, as
  an embedding's is (see Changed); its weight its `Source`'s, else its
  column's `Source`'s, else the column's entry of `weights`; its random
  directions are drawn from `SeedSequence([random_state, k, 1])`.
  Its columns are named `<column>__statistics__<name>`; `methods_`,
  `selected_` and the new `origins_`, the source of each output column, key
  it `("statistics", column)`; `statistics_` holds its fitted encoder; and
  `sources_` gives it as the column, so that removing the column at the
  Tabularizer's output removes both. Beside a block, `image.Pretrained`
  with `append=None` keeps no statistic in its embedding: the bounds under
  `stretch="item"` and the fraction clipped under `"context"`, which
  `image.Statistics` lacks, join the block as `stretch_low0`,
  `stretch_high0` and `stretch_clipped0` onwards; used alone it appends as
  before. [#669](https://github.com/biprateep/lazy-tfm/issues/669)
  measured the idea with two columns of items, `image.Pretrained` beside
  an `image_statistics` column, on one fold of mango_mass (182 test rows):
  CRPS was 29% to 44% lower than with `append=("mean", "std")` reduced
  with the embedding; #685 measured the block itself (see Changed). The
  encoder benchmark takes `--statistics off on`
  ([#675](https://github.com/biprateep/lazy-tfm/issues/675)).
- The budget per source that this release first took as a mapping in
  `n_columns`
  ([#674](https://github.com/biprateep/lazy-tfm/issues/674)) is replaced,
  before its release, by `Source(columns=...)`: `n_columns` takes only an
  integer or `None`, and the encoder benchmark's `--n-columns` no mapping
  ([#677](https://github.com/biprateep/lazy-tfm/issues/677)).
- `Tabularizer` takes `reducer="pls"` and `reducer="random"`, two reducers
  that train nothing. `"pls"` keeps the partial least squares directions of
  each source, whose scores covary most with the targets given to `fit`, the
  fewest whose cross-validated Q² is within one standard error of the best,
  and ranks them by their share of that Q² times the source's weight; a source
  that does not predict out of fold, or has fewer than 20 rows, keeps no
  column, and `explain` says so if `expand` opens it. It needs `y` when it
  reduces. `"random"` keeps orthonormal directions drawn from `random_state`
  and shares the columns among the sources in proportion to their weights.
  Both keep each column within its source, so a missing item is still `NaN` in
  its own columns alone, and the gradient methods run through them; their
  columns are named `__pls0` and `__rp0` onwards. `plot_importance` labels the
  reduced columns of an opened column by the reducer that made them, `pc`,
  `pls`, `rp` or `z` for an adaptive reducer, where it labelled them all `pc`
  ([#651](https://github.com/biprateep/lazy-tfm/issues/651)).
- Causilo 1.0 has a differentiable forward pass under an explicit
  `transforms`, so the gradient methods of `lazy.interp` and the adaptive
  reducer run on `LazyModel("causilo", version="v1.0", transforms=("none",))`.
  The pass computes Causilo's standardized view on the graph, equal to
  upstream's to float32 rounding, and runs upstream's network as `predict` does; its
  means match `predict` to float32 rounding
  ([#618](https://github.com/biprateep/lazy-tfm/issues/618)).
- Causilo 1.5 has a differentiable forward pass under an explicit
  `transforms` too. The pass orders the columns and computes the
  standardized view as upstream does, on the graph, equal to upstream's to
  float32 rounding, and runs upstream's network on the graph; on a CPU its means
  match `predict` to float64 rounding. Causilo 1.5 ranks each value among
  the context's values of its column, so the gradient methods smooth the
  ranks of the queries, as for TabPFN v3.5
  ([#618](https://github.com/biprateep/lazy-tfm/issues/618)).
- The differentiable passes of Causilo 1.0 and 1.5 read a missing value,
  `NaN`, in the context and in the queries, as `predict` does, with a
  gradient of 0 in the missing value (`differentiable_missing`). Causilo
  1.5's smoothed ranks count only the present context values of each
  column, as upstream's ranks do
  ([#618](https://github.com/biprateep/lazy-tfm/issues/618)).
- TabPFN v3.5's default recipe has a differentiable forward pass, so the
  gradient methods of `lazy.interp` and the adaptive reducer run on
  `LazyModel("tabpfn")` with no change of recipe, and so does TabPFN's soft
  clip at any `outlier_threshold`. The pass adds the fingerprint and softly
  clips the columns as `predict` does, and runs each member's transform of
  the target; its means match `predict` to float32
  rounding. A fit whose members read subsets of the columns (above 768) still
  has no pass ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- TabICL's default recipe has a differentiable forward pass too, as has its
  soft clip at any `outlier_threshold`: the pass runs the `"none"` and
  `"power"` members and the clip as `predict` does, to float32 rounding. A
  `"power"` member's Yeo-Johnson powers are fitted again for a context that
  moves, with the gradient of their fit, so `explain_context` and the
  adaptive reducer run on `LazyModel("tabicl")` too
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- Causilo 1.5's default recipe has a differentiable forward pass too, so the
  gradient methods of `lazy.interp`, `explain_context` and the adaptive
  reducer run on `LazyModel("causilo")` with no change of recipe. The pass
  computes the three views of the columns on the graph (standardized,
  robust-scaled and Gaussian ranks), equal to upstream's bit for bit on the
  tested tables, flips the signs of each member's columns and target, runs
  every member, and trims and averages their quantiles as `predict` does; on
  a CPU its means match `predict` to float64 rounding. The Gaussian ranks of
  the context take no gradient, as they are steps; those of a query
  interpolate between the context's values, which the gradient reaches.
  The pass runs the members one at a time and runs each again in the
  backward pass rather than keep its activations, so its memory does not
  grow with `n_estimators`
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397),
  [#618](https://github.com/biprateep/lazy-tfm/issues/618)).
- Kumo Tabular's default recipe has a differentiable forward pass, so the
  gradient methods of `lazy.interp`, `explain_context` and the adaptive
  reducer run on `LazyModel("kumo")` with no change of recipe, and so does
  its soft clip at any `outlier_threshold`. The pass makes each member's
  features in torch, with the fitted statistics of upstream's recipe and
  their gradients, equal to upstream's bit for bit on the tested tables, and
  trims and averages the members' quantiles as `predict` does; on a CPU its
  quantiles equal those of `predict` bit for bit. The pass runs each member
  again in the backward pass rather than keep its activations, so its memory
  hardly grows with `n_estimators`. The trimmed mean of a differentiable
  pass now sums its members in numpy's order, so that it equals `predict`'s
  bit for bit ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- Causilo 1.0's default recipe has a differentiable forward pass too. The
  pass computes its four views of the columns on the graph (standardized,
  Gaussian ranks, robust-scaled and power-transformed), equal to upstream's
  bit for bit on the tested tables, gives each member its own order of the
  columns, runs every member, and averages their quantiles as `predict`
  does; on a CPU its means match `predict` to float64 rounding. The
  Yeo-Johnson powers of the power view take the gradient of their fit. As
  for 1.5, the members run one at a time, so the pass's memory does not grow
  with `n_estimators`
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397),
  [#618](https://github.com/biprateep/lazy-tfm/issues/618)).
- TabFM's default recipe has a differentiable forward pass too, as has its
  soft clip at any `outlier_threshold`, so the gradient methods of
  `lazy.interp`, `explain_context` and the adaptive reducer run on
  `LazyModel("tabfm")` with no change of recipe. The pass fits every
  classifier of the hierarchy on the context it is given and computes its
  `"none"` and `"power"` members' features on the graph, with the
  gradient of those steps, the Yeo-Johnson powers' from their fit, and
  takes their values from upstream's fit, so that the network reads what
  `predict` hands it, bit for bit. It averages the
  members' logits as `predict` does; on a CPU its means match `predict` to
  float64 rounding ($6\times 10^{-16}$ of the targets' standard deviation
  with the v1.0 checkpoint)
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- LimiX-2's default recipe has a differentiable forward pass, so the
  gradient methods of `lazy.interp`, `explain_context` and the adaptive
  reducer run on `LazyModel("limix")` with no change of recipe. The pass
  fits each member's pipeline again on the context it is given and takes the
  member's views from it, equal to those `predict` reads bit for bit, with
  the gradient of the same steps written in torch: the uniform quantile
  transform, the SVD components, and the Yeo-Johnson power transform and its
  standardizations, every statistic fitted on the context on the graph. On a
  CPU, with the checkpoint, its means match `predict` without the key/value
  cache to float64 rounding. The pass runs each member's network again in
  the backward pass rather than keep its activations, so its memory does not
  grow with `n_estimators`. In a constant context, a member whose context is
  the one it was fitted on reads the key/value cache its fit kept, and the
  backward pass recomputes the queries' pass layer by layer: on a 16 GB GPU
  capped at 13.5 GiB, one row's gradient against 3,000 context rows of 10
  columns peaks at 5.8 GiB under the default recipe and 4.3 GiB under
  `transforms=("none",)`, where it peaked at 7.7 and 5.7 GiB, and the pass
  of 100 queries against 8,000 rows, which ran out of memory, peaks 1.3 GiB
  above the fitted model
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- The gradient checks of `lazy.testing.backend_checks` fit under the
  caller's `transforms` and `outlier_threshold` when it gives them and the
  backend's pass runs that recipe, so that they check a backend's own
  recipe; otherwise they fit under `transforms=("none",)` and
  `outlier_threshold=None`, as before.
- `lazy.encoders.AdaptiveReducer` takes `objective`: `"nll"`, `"crps"` or
  `"auto"`, the default, which trains a model that predicts quantiles, such as
  TabICL, on the CRPS and another on the NLL. `history_` names its columns
  after the objective
  ([#613](https://github.com/biprateep/lazy-tfm/issues/613)).
- `lazy.encoders.Network` takes `train` and `random_state`: `fit` trains its
  copy of the module on the items and their targets, then freezes it.
  `lazy.encoders.Supervised` is a trainer through a temporary head that
  predicts the bin of each target, with early stopping on a held-out share.
  The `Tabularizer` now passes the targets to each encoder's `fit`, and seeds
  an encoder whose `random_state` is `None`
  ([#578](https://github.com/biprateep/lazy-tfm/issues/578)).
  An encoder of your own whose `fit` takes no `y`, as `def fit(self, X)`,
  now fails in a `Tabularizer` fitted with targets: give it `y=None`, as
  scikit-learn asks.
- `lazy.image.Pretrained` takes `append`, the statistics of each band
  appended to the embedding (`"low"`, `"high"`, `"mean"`, `"std"` and
  `"clipped"`), and `stretch_percentiles` and `stretch_softening`, which set
  the stretch of an image that is not 8-bit. After `fit` at
  `stretch="context"`, `clipped_` gives the fraction of each band's flux that
  the stretch saturates
  ([#575](https://github.com/biprateep/lazy-tfm/issues/575),
  [#577](https://github.com/biprateep/lazy-tfm/issues/577)).
- `lazy.encoders.Network` makes an encoder of any torch module, without a
  subclass. It reads images with any number of bands, series or texts, runs
  the module frozen at its own precision, sets its width in `fit`, keys the
  cache by a digest of the weights, and passes gradients to the items when
  its `preprocess` is written in torch
  ([#578](https://github.com/biprateep/lazy-tfm/issues/578)).
- `BaseEncoder.precision`: the float type an encoder computes in, float64
  by default and float32 for the pretrained encoders. A `Tabularizer`
  reads a variation below its rounding as none.
- `lazy.datasets.load_dataset("tabarena_<name>")` loads TabArena's 13
  regression tasks from OpenML, and `split=True, fold=k` gives TabArena's
  split `k` of each, from the task's own split file
  ([#583](https://github.com/biprateep/lazy-tfm/issues/583)).
- `lazy.datasets.load_dataset("ctr23_<name>")` loads the 35 regression tasks
  of OpenML-CTR23, with `split=True, fold=k` as for TabArena
  ([#585](https://github.com/biprateep/lazy-tfm/issues/585)).
- `lazy.image.Pretrained(stretch="context")` stretches every image that is
  not 8-bit with one set of bounds per band, the 1st and 99th percentiles of
  all the pixels of the images that `fit` gets. Brightness and colour then
  compare across images. The default, `stretch="item"`, stretches each image
  by its own percentiles, as before.
- `lazy.time.Pretrained` and `lazy.text.Pretrained` warn, with a
  `LazyWarning`, once per `transform` (and so once per `fit_transform`)
  that reads only part of some items: a series longer than the network's
  context, of which it reads the last values, or a text with more tokens
  than the network reads, of which it reads the first. The warning counts
  the items cut, those the cache serves included, gives the largest share
  of one that is dropped, and says that the part dropped gets no
  attribution. The embeddings do not change. To count the tokens of texts
  that the cache serves, `lazy.text.Pretrained` loads a tokenizer, fetching
  only its files if they are not cached, but not the network; if it cannot,
  it returns the embeddings with a warning that it could not count them
  ([#581](https://github.com/biprateep/lazy-tfm/issues/581)).

### Changed

- `lazy.text.Pretrained` sets a per-recipe `max_batch_tokens` default via
  `max_batch_tokens=None` (`4,096` for `Qwen3-Embedding-0.6B` so long-context
  batches fit on 16 GB GPUs without memory errors, and `32,768` for all other
  models). Pass a positive integer explicitly to `max_batch_tokens` to
  override the per-model limit
  ([#710](https://github.com/biprateep/lazy-tfm/issues/710)).
- Each training step of an adaptive reducer (`reducer="mlp"` or a module)
  now runs one member of the model's ensemble, drawn at random from the
  generator of `random_state`, in place of every member:
  `AdaptiveReducer(members_per_step=1)`, the new default. A step's memory
  and time then grow with its members, not with the ensemble's, and a step
  lowers the loss of that member's density, not of the ensemble's. The
  validation loss, and so the best step and the comparison with the
  default, still reads every member. `members_per_step=None` runs every
  member at each step and gives the former training, to the bit, as does a
  model of one member or a value of at least the model's members. This
  changes the trained network, and so the output, of every adaptive reducer
  of a model of more than one member that leaves `members_per_step` unset.
  An `AdaptiveReducer` pickled before this change runs every member; a
  Tabularizer whose `reducer` is `"mlp"` or a module builds its
  `AdaptiveReducer` at fit, so it trains with one member per step,
  pickled or not. A backend's
  differentiable pass takes `members`, the members to run, and runs only
  those; the reducer refuses, before it fits anything, a backend whose pass
  does not take it and has a group of more than one member, with an error
  that names `members_per_step=None`
  ([#570](https://github.com/biprateep/lazy-tfm/issues/570)).
- `image.Statistics` and `image.Pixels` default to `n_channels=None`, which
  reads each image with its own channels, as `image.Pretrained` reads it:
  an 8-bit file or Pillow image as RGB, grey included, as the former
  default of 3 read it, a file of one channel of more than 8 bits as one
  channel, and an array as it is, 1 channel for two dimensions and the
  length of the last axis for three. `fit` sets `n_channels_` from the first
  image that is not missing. A grey array or an array of 4 or more
  channels, which the former default refused, is now read; an array that
  looks like (channels, height, width) is still refused, and an image of
  another number of channels than the first raises an error that says how
  to set `n_channels`
  ([#697](https://github.com/biprateep/lazy-tfm/issues/697)).
- `image.Pretrained` no longer refuses an image of 2, 4 or more bands, other
  than an 8-bit array of 4, which is RGBA (see Added), and warns when an image
  has neither 1 nor 3 bands at `bands="auto"`. An array that looks
  like (bands, height, width) is refused, and an 8-bit RGBA array loses its
  alpha before an augmentation too, so that one that makes it float, such
  as `Rescale`, does not make the alpha a band. Its forward takes a tensor
  whose bands give the columns of the images `fit` got: at `"auto"`, a
  tensor of one band and one of 3 give the same columns, so either is taken
  when `fit` got either
  ([#697](https://github.com/biprateep/lazy-tfm/issues/697)).
- `encoders.Network` of series reads a series with gaps, by default by
  interpolation, where it raised an error; `missing="refuse"` keeps the
  error ([#700](https://github.com/biprateep/lazy-tfm/issues/700)).
- A boolean target warns with a `FutureWarning`: it is, or will be, read
  as two classes. TabICL and TabPFN v3.5 and v3.5-fast, TabPFN's default,
  classify, so they read it as two classes now, where they ran a
  regression on 0 and 1 before; the other backends, and TabPFN's older
  versions, still run that regression, unchanged, until they classify.
  Pass `task="regression"` to keep the regression without the warning
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)).
- A backend's constructor takes two more uniform parameters, `task` and
  `class_shuffle`, so a backend in a package of its own must add them to
  register ([#695](https://github.com/biprateep/lazy-tfm/issues/695)).
- A backend that classifies declares the classes each of its versions
  takes in `max_classes`, so a subclass, in a package of its own, that
  adds versions to TabICL or TabPFN must declare `max_classes` for each of
  them to register ([#695](https://github.com/biprateep/lazy-tfm/issues/695)).
- A pandas categorical target is classes, even when its categories are
  numbers; before, it was a regression on those numbers. Pass
  `task="regression"`, or cast the target to float, to keep the regression
  ([#695](https://github.com/biprateep/lazy-tfm/issues/695)).
- `lazy.interp.explain` and `explain_context`, on a pipeline whose
  `Tabularizer` kept a trained adaptive network, take a different context
  for the methods that keep the fitted pipeline: the gradient methods and
  `exact=False` need the rows of `Tabularizer.context_rows_`, on which the
  model is now fitted, and refuse the whole context, with an error that
  names those rows. The methods that refit the pipeline still take the
  whole context, and now fit the steps after the trained reducer and the
  model on the rows that its new network leaves, at a stage
  (`at="tabularizer"`) too. At a stage of an ensemble whose members'
  reducers have other `random_state`s, and so leave other rows, the rest
  is fitted on the rows that every member leaves, with a warning that gives
  their share; the error of a method that keeps such a fitted ensemble says
  that no one context is every member's. The default seeding gives every
  member's reducer the same `random_state`
  ([#687](https://github.com/biprateep/lazy-tfm/issues/687)).
- An item that is entirely missing is a missing item, as `None` is, for
  every encoder: an array, list or tuple of any shape that is empty or has no
  finite value, such as a time series or an image of `NaN`. It gets a row of
  `NaN`, augmentations pass it unchanged, an image encoder's `fit` skips it,
  and an attribution gives its values nothing. `lazy.time.Statistics`,
  `Spectrum` and `Pretrained` raised an error for the whole column for such
  a series, and the image encoders for such an image. An item is read as
  `np.asarray(item, dtype=float)` reads it, so a list of `None` or `pd.NA`,
  a pandas Series or a nullable float array of missing values is one too;
  a masked array is read without its mask. An item with some finite values
  follows its encoder's rules as before: an image with some `NaN` is still
  refused, and an item of the wrong shape still raises. A string, even an
  empty one, is a text
  ([#689](https://github.com/biprateep/lazy-tfm/issues/689)).
- The `Tabularizer`'s defaults are now `table="corr"` and
  `statistics=True`: the table's own columns are selected, raw, by their
  association with the targets' ranks, in place of being reduced by
  `reducer` beside the embeddings, and each column of images gets a block
  of statistics beside its embedding. Columns of text and of time series
  get no block, as before, nor does a column whose encoder is already
  `"image_statistics"`, which the block would repeat, unless its own
  `Source` asks for one. The block reads arrays of shape (height, width)
  or (height, width, channels), files and Pillow images; a column of other
  items, such as arrays with the channels first, raises a `ValueError`
  naming the column and `statistics=False`. A block whose `Source` sets no
  method is now reduced by `reducer`, PCA by default, in the shared
  budget, as an embedding is; it no longer takes the table's method, and
  its own `Source` still sets any. `"corr"` reads targets that are not
  numbers, such as strings, booleans or a pandas categorical, as classes:
  a numeric column by the Kruskal-Wallis test of its ranks over the
  classes, and a category by the chi-squared test of independence, on the
  same scale of log p-values; integers stay numbers. A `fit` without
  targets, outside a pipeline, reduces the table by `"pca"` instead, with
  a warning that names `table='corr'` and the ways out, as `"corr"` does.
  This changes the output of every Tabularizer that left `table` or
  `statistics` unset; `table="reduce", statistics=False` gives the former
  output, to the bit, except a `"pls"` fit that keeps no column of its
  sources (below). A Tabularizer pickled before this change keeps the
  settings it was built with, and transforms as before. A torch module as
  `reducer`, which sets no method of any source, now needs
  `table="reduce", statistics=False` to keep the input it was sized for:
  the default table's method is refused, with an error that names both
  ways out, and a module that cannot read the input that a block of
  statistics widens raises an error that gives each source's width. On 8 MulTaBench
  regression tables (fold 0, at most 5,000 training and 2,000 test rows,
  seeds 42 to 44, TabPFN v3.5 and TabICL v2, CLIP ViT-B/16 and
  E5-small-v2, `n_columns=120`, equal weights), the table selected by
  `"corr"` beside a block selected by `"corr"` lowered the mean CRPS by
  5.3% against the former default, and on the 4 tables with images the
  block reduced by PCA lowered it by 11.1%; the encoders guide gives the
  figures ([#685](https://github.com/biprateep/lazy-tfm/issues/685)).
- For backend authors: `_forward_group` and `_forward_members` take a
  keyword `context_moves`, true when the context may hold other values than
  the fit's, as while an adaptive reducer trains; a step that the backend's
  package fitted on the context is then to be fitted again on the context
  passed. `_differentiable_density` passes it only when it is true, so a
  backend written before it still serves the gradient methods of
  `lazy.interp`, and an adaptive reducer refuses, with an error that says
  so, a backend whose hook does not take it. `lazy.testing.backend_checks`
  has a check of it, `the_gradient_pass_follows_a_context_that_moves`: the
  pass on a context moved nonlinearly gives the means of `predict` of the
  model fitted on that context, to 1e-5 of the targets' standard deviation.
- `reducer="mlp"` (`AdaptiveReducer`) is a network that reads every source
  at its full width, the weighted standardized embeddings and table, where
  it started at the principal components and learned a correction to them.
  It gives as many columns as the default reduction (each source cut by its
  own method, as `reducer="pca"` cuts it with the same `Source` settings,
  but that the sources sharing the budget are reduced even where their
  columns fit in it) does within `n_columns`, and the Tabularizer keeps it
  only if its validation loss beats the default's by more than one standard
  error of their difference over the validation queries; otherwise, and
  with fewer than 2 validation queries, it keeps the default. The default
  it is compared with is fitted again without the validation queries, and
  scored by the model's predictions, so `"pls"` and `"corr"` read none of
  their targets and a category that the default selects is read as it
  is. Outside a `LazyPipeline`, and before training, it gives that
  default, named as `"pca"` names it, where it gave the principal
  components named `__z0`. `AdaptiveReducer(architecture=...)` takes four
  designs: `"separate"` (the default for now), one network per source,
  each giving that source's share of the default's columns, so that each
  column reads one source and a missing item's columns are `NaN`;
  `"shared"`, an encoder per source feeding one output layer; `"joint"`,
  one network over every source; and `"linear"`, one linear map. The last
  three name their columns `embedding__z0` onwards, as a module does, and
  mix the sources for `lazy.interp`. Each network starts from random
  weights, scaled so that each unit and output column has mean 0 and
  variance 1 over the context, and trains by AdamW with
  `weight_decay=0.01`; `hidden` defaults to 32, where it was 64. The new
  fitted attributes `kept_` (`"network"` or `"default"`) and
  `default_loss_` say which reduction the Tabularizer kept and the
  default's validation loss, and `LazyPipeline.provenance_` records
  `kept_` under `"trained"`. `best_step_` is the network's best step. A
  `Source` with a method or a budget of its own now sets the default's
  cut of its source, and the `"separate"` network's share of it, whose
  columns follow the default's order; a block of statistics is one more
  source, named `<column>__statistics__z0` by `"separate"`; a column of
  items or a block cannot pass unchanged (`columns=None`) beside
  `reducer="mlp"`. A table that passes unchanged by `columns=None`
  (`table="keep"`) passes whole beside the network, which reads none of
  its columns in any design, and its columns must then be numeric; one
  that the default passes whole only because a budget of its own or a
  selection's share covers its columns is a source of the network as any
  other, which reads it, a category one-hot, and gives as many columns for
  it as the default keeps.
  A source of weight 0 to which the default still gives columns is read by
  the network as if its weight were 1: a weight sets a source's claim on
  the budget. If the default cannot be fitted again without the validation
  queries, as when they leave one item of a column, the Tabularizer warns
  and keeps the default untrained, with a `default_loss_` of `NaN`. Block
  dropout drops an item's embedding and its block of statistics together,
  as an item that a row lacks has neither, so a table of one column of
  items drops nothing. The trained reducer removes no information before
  its network reads it: a source's method and budget set the default's
  cut, and so the network's width, while the network reads every column
  of every source, a table that the default selects from included; the
  adaptive reducer's guide has a table of each setting's role and a figure.
  A module as `reducer` keeps its contract: it reads the standardized
  sources and the mask, starts as given, is compared with no default, and
  trains by Adam unless `weight_decay` is given. A Tabularizer pickled with
  the former network, by 0.7.0 or since, loads and transforms as it did; a
  refit trains the new design, as does an `AdaptiveReducer` pickled before
  `architecture`. This changes the output of every pipeline with
  `reducer="mlp"`. Which design, if any, beats the default is not measured
  yet; the encoder benchmark runs each as `--reducers mlp:<architecture>`
  and records `kept_`
  ([#678](https://github.com/biprateep/lazy-tfm/issues/678)).
- With `"pls"`, when it keeps no column of any source it reduces, though
  the budget gave one of them room, those sources are reduced by `"pca"`
  instead, with a warning, whatever passes, is kept or is selected beside
  them, where the first kept one column of zeros, which TabPFN refuses.
  The warning and the error of `"pls"` name what set it, `reducer='pls'`
  as before, or the `Source` or `table` shortcut. This changes the output
  of such fits
  ([#677](https://github.com/biprateep/lazy-tfm/issues/677)).
- On a CUDA GPU with memory of its own, TabICL sets upstream's `batch_size`,
  the most members per pass, to the largest of 8, 4, 2 or 1 whose column
  embeddings, beside the key/value caches recorded before them, take at most
  0.6 of the memory the process may still allocate: its allowance less what it
  has allocated, not less what other processes hold. The fit plans for its
  context and each prediction for its own rows. Before, a pass of 4 members
  whose embeddings took more than half the free memory left them in
  page-locked host memory, which PyTorch rounds up to a power of two and keeps
  cached. On a 16 GB GPU, a fit of 773 columns by 5,000 context rows was
  stopped when the system's memory in use passed 20 GiB; with 2 members per
  pass it peaked at 2.2 GiB of host memory and took 10.0 s (see the TabICL
  page for the setup). Where not even one member's embeddings fit, they wait
  in ordinary host memory, one member at a time, with a `PerformanceWarning`;
  caches that alone exceed the share warn too, and keep the embeddings on the
  GPU. On a CPU, an Apple GPU and an integrated GPU, upstream's own choice
  stands. Under a plan, upstream's chunks of rows and columns are sized for a
  quarter of the allowance, raised to 2 GiB, but for no more than the room the
  plan leaves: the allowance less the network's weights, the embeddings and
  key/value caches the plan counts from their shapes, and 512 MiB for the CUDA
  context. They are never sized for the memory free at the time. With both,
  another process's use of the GPU no longer changes the answer unless it holds
  memory the plan counts on. A chunk that then runs out of memory, which
  upstream runs again in smaller chunks, raises a `PerformanceWarning` once
  upstream has recovered, and so does a plan that leaves less room than the
  smallest chunk needs. On a 16 GB GPU, models of 120, 520 and 773 columns gave
  the same bits with the free memory reported 5 GiB lower and with 3 GiB held
  outside PyTorch's allocator; a fit of 1,400 columns capped at 0.3, whose
  caches crowd the allowance, held up to 99.6% of it. By the rounding of
  mixed precision, the chunks change TabICL's answers on a GPU at every width,
  and fewer members per pass change them for wide inputs.
  `provenance_["tabicl"]` records, for each regressor of each group, the plan
  of its context pass, `"batch_size"` and `"planned_offload"`, in place of one
  `"batch_size"` ([#666](https://github.com/biprateep/lazy-tfm/issues/666)).
- The default network of `image.Pretrained`, and so of the `"image"` encoder,
  is CLIP ViT-B/16 (`model="clip-vit-base-patch16"`) where it was DINOv2-small
  with registers; `framing="crop"` stays the default. This changes the outputs
  of every pipeline that uses the default image encoder: the embedding has 512
  columns where it had 384, and 518 with the default statistics where it had
  390. Embeddings that DINOv2-small filed in the cache are not read for CLIP,
  so the first call downloads CLIP's weights, about 599 MB against 88 MB, and
  encodes the images again. On four tables of images of MulTaBench (split
  `10k`, fold 0, at most 5,000 training and 2,000 test rows, TabPFN v3.5 and
  TabICL v2, PCA to 120 columns, seeds 42 to 44, an RTX 5080), CLIP lowered
  the CRPS by 3.4% to 19.0% against DINOv2-small; the encoders guide gives the
  figures. `model="dinov2-with-registers-small"` gives the former default
  ([#672](https://github.com/biprateep/lazy-tfm/issues/672)).
- `image.Pretrained` files every statistic of each band (`low`, `high`, `mean`,
  `std` and `clipped`) in the embedding cache with the network's embedding, and
  `append` chooses among them after the cache, so `append` is no longer part of
  the cache's key. A change of `append` then reads the cache: on an AMD Ryzen 7
  9800X3D with 3 threads, a `transform` of 57 images of 64 by 64 pixels with
  DINOv2-small after a change of `append` took 0.0093 s where it took 3.0 s. A
  `transform` that the cache serves whole costs the time and the memory it did.
  The statistics are computed on the network's device by the same operations as
  before, except for a scaling by a power of 2, which is exact, so the outputs
  are the same to the bit (measured on a CPU), except where the standard
  deviation went wrong before. The scaling keeps it from overflowing for a band
  of values above about 1e154, which made `transform` refuse such an image when
  `append` held `"std"`, and from underflowing for a band whose values are all
  below about 1e-154, where it could be wrong by 100%. A row filed before this
  change is narrower, so the cache reads it as missing: each image's network
  runs once more, and its new row replaces the old one. A subclass of
  `BaseEncoder` can do the same through `_cached_width`, `_output_columns` and
  `_AFTER_CACHE` ([#607](https://github.com/biprateep/lazy-tfm/issues/607)).
- Causilo 1.0's predictions on a CPU, and LimiX-2's, moved by up to 3e-6 of
  the targets' standard deviation, since each backend's network is now frozen
  as it loads (see Fixed). Causilo 1.0 on a CPU no longer equals upstream's
  own `CausiloRegressor` bit for bit; 1.5 still does
  ([#637](https://github.com/biprateep/lazy-tfm/issues/637)).
- `image.Pretrained` sends 8-bit images to its network's device as bytes,
  and converts them to float64 there, an eighth of the bytes it sent. On an
  NVIDIA RTX 5080, 8-bit photographs embed 2.0 to 2.6 times as fast at 256
  by 256 pixels, and 5.9 to 11 times as fast at 512 by 512, with DINOv2-small
  and Zoobot. The embeddings are the same to the bit
  ([#606](https://github.com/biprateep/lazy-tfm/issues/606)).
- `lazy.image.Pretrained(stretch="context")` appends each band's mean,
  standard deviation and fraction of its flux clipped by the stretch
  (`mean0` to `clipped2`), computed on the image before the stretch. Before,
  it appended nothing, so the brightness of the cores that the clip
  saturates reached the model nowhere. `stretch="item"` is unchanged
  ([#575](https://github.com/biprateep/lazy-tfm/issues/575),
  [#577](https://github.com/biprateep/lazy-tfm/issues/577)).
- `lazy.interp.explain(method="integrated_gradients")` takes 128 steps by
  default, where it took 32. On TabICL, on two datasets, the median error of
  the sum of the mean's attributions fell from 6% to 19% of the gain to under
  2%. The smoothing of a ranking model, such as TabPFN v3.5, narrows with
  `n_steps`, so its attributions change too. Each row takes four times the
  backward passes it took. A context that the gradient
  methods refuse for a model that predicts in mixed precision now says to
  fit it with `mixed_precision=False`
  ([#414](https://github.com/biprateep/lazy-tfm/issues/414)).
- `image.Pretrained` stretches and resamples images on its network's
  device, consecutive images of one shape at a time. On an NVIDIA RTX 5080,
  DINOv2-small embeds 64 by 64 flux cutouts 2.4 to 2.7 times as fast, and
  Zoobot 2.7 to 3.7 times. The embeddings are the same to the bit
  ([#571](https://github.com/biprateep/lazy-tfm/issues/571)).
- `Explanation.table()` is indexed by the index of the `X` that
  `lazy.interp.explain` got, which `Explanation.index` holds, in place of
  positions from 0. When the columns have names, the tables that `explain`
  passes to the model and to a pipeline's steps carry the labels of their
  rows as well, so a step can find a row by its label. A shuffled or masked copy of a row keeps that
  row's label ([#580](https://github.com/biprateep/lazy-tfm/issues/580)).
  `lazy.interp.explain_context` does the same: a clone fitted without a
  context row gets the other rows by their labels
  ([#590](https://github.com/biprateep/lazy-tfm/issues/590)).
- The adaptive reducer trains episodically, as a network trains in
  mini-batches: each step draws its own training queries,
  `AdaptiveReducer(query_size=256)` by default, and reads them against the
  other rows, the whole context but the validation queries by default
  (`support_size=None`). The support is a constant of each step, so the
  gradient reaches the network through the queries alone; TabPFN encodes it
  once without autograd, through upstream's cache of attention keys and
  values, which gives the same densities to float rounding. A step's GPU
  memory is then about a prediction's on the same context, and the network
  no longer fits one fixed split. Validation runs at each step through
  `validate_first` (20), then at each multiple of `validate_every` (10);
  training stops after `patience` validations (3) without a lower validation
  loss, but not before step `validate_first`, so a training whose validation
  loss never falls below step 0's stops at step 20 and keeps step 0
  ([#665](https://github.com/biprateep/lazy-tfm/issues/665)). `fit` warns
  when the validation loss was still falling at the last step.
  `reducer="mlp"` gives other columns and predictions for the same seed
  ([#553](https://github.com/biprateep/lazy-tfm/issues/553)). An
  `AdaptiveReducer` pickled by 0.7.0 loads with the new settings at the
  values of its training: `validate_first=0`, `validate_every=1`,
  `patience=None`, `objective="nll"`, `support_size=None` and
  `query_size=None`. A refit still draws each step's episode anew, where
  0.7.0 trained on one fixed split, so it does not reproduce 0.7.0's network.
- An encoder that scales an item by the item's own statistics now ends its
  embedding with that scale, so that the model still reads what the scaling
  removes. The columns it had before are unchanged, but a `Tabularizer`
  reduces the new columns with them, so the predictions of a pipeline with
  such a column change:
  - `lazy.image.Pretrained`, at `stretch="item"`, ends each embedding with
    the bounds of the stretch of each band, `low0` to `high2` (six columns):
    an image's brightness and colour. An 8-bit image has the bounds 0 and
    255. The golden embeddings of the image networks are recorded again.
  - `lazy.time.Spectrum` ends each row with the series' `mean` and `scale`,
    which its shares of the variance leave out (`n_octaves + 3` columns).
  - `lazy.text.Hashing` ends each row with `norm`, the length of the row of
    hashed n-grams before it is scaled to unit length (`n_features + 1`
    columns).
- `lazy.image.Pretrained.forward` takes an image that is not 8-bit as it is
  given, and stretches it on the autograd graph, so a gradient method of
  `lazy.interp` reaches the raw values, such as fluxes. Such a column behind
  `lazy.augment.Crop` or `Mask` now passes the gradient instead of being a
  barrier. A column of 8-bit images that an augmentation makes float stays a
  barrier.
- A model saved with 0.7.0 whose pipeline encodes a column with
  `lazy.image.Pretrained`, `lazy.time.Spectrum` or `lazy.text.Hashing` must
  be fitted again, since those embeddings have new columns.
- The "Messy inputs" tutorial fits the model on the Ames table with its
  categorical columns as they are, and explains `categorical_features` in
  place of encoding the categories with `OrdinalEncoder`
  ([#386](https://github.com/biprateep/lazy-tfm/issues/386)).

### Removed

- The Seldon backend is removed, with `lazy.SeldonQuantile`, the module
  `lazy.models.seldon`, its checkpoints `seldon:seldon` and
  `seldon:seldon-mini`, and the `seldon` extra
  ([#628](https://github.com/biprateep/lazy-tfm/issues/628)). The `seldon`
  extra conflicted with the `kumo` extra, so `all` left it out; `all` now
  installs every backend in one environment. `LazyModel("seldon")` now raises
  `lazy.UnknownNameError`, as for any name the registry does not know. A
  user can still add Seldon outside this repository, as a backend in a
  package of their own (the entry point group `lazy_tfm.backends`) or with
  `lazy.models.register`.

### Fixed

- `Tabularizer` skips categorical table columns that have no finite values in
  `fit` (such as sparse columns that are all `NaN` in a sample split), emitting
  a `LazyWarning` and encoding them to zero columns rather than crashing inside
  `OneHotEncoder.fit` ([#710](https://github.com/biprateep/lazy-tfm/issues/710)).
- `lazy.image.Pretrained` at `bands="auto"` no longer warns for single-band
  greyscale images, warning only when images have neither 1 nor 3 bands
  ([#710](https://github.com/biprateep/lazy-tfm/issues/710)).
- `BaseEncoder._identity_head()` checks `cls.__module__` and `<locals>` inside
  the default method, so script-defined and function-local subclasses that
  override `_identity_head()` can use the embedding cache
  ([#710](https://github.com/biprateep/lazy-tfm/issues/710)).
- `lazy.encoders.Network.fit` keeps reachable `staticmethod` and `classmethod`
  attributes shared when deep-copying a module, avoiding pickling failures on
  third-party PyTorch modules such as `paris-noah/MantisV2`
  ([#710](https://github.com/biprateep/lazy-tfm/issues/710)).
- The adaptive reducer no longer fits the columns of its context rows to
  their own targets. Each step drew its training queries and its support
  rows from the same rows, so every support row was a training query in
  other steps, and the model learned to trust columns fitted to its own
  context's targets; the validation and the final model read those rows
  as their context too. The rows are now split once into support rows,
  training queries and validation queries, apart for the whole training:
  `query_fraction` is the share of the rows that are training queries, of
  which each step draws `query_size`, never support rows, and
  `support_size` caps the draw of each step from the support rows, and the
  support that the validation reads. The validation queries are split in
  two halves: one chooses the network's best step, which `history_`'s
  validation loss is of, and the other decides whether it beats the
  default, which `default_loss_` is of. The network's model reads the
  support rows there, and the default's the support rows and a draw of the
  training queries, as many as keep the ratio of their contexts when
  deployed, `n / (n - n_queries)`, also when `support_size` caps the
  support; the draw has its own generator, spawned from `random_state`. A
  network kept after a step of training has its model read every row but
  the training queries as its context, which the new
  `Tabularizer.context_rows_` lists; a kept default's reads every row, as
  before, and so does a network kept at step 0, which read no target. Under
  the NLL, a step draws only training queries whose target is inside the
  model's buckets where any are, so that a few far targets no longer make
  every step's loss infinite. A trained reducer's outputs change for the
  same inputs and seed, and a context needs at least 4 validation queries
  for `network="mlp"`, 2 of which decide, and 1 for a module; a pipeline
  pickled before `context_rows_` existed has none, and its model read every
  row ([#687](https://github.com/biprateep/lazy-tfm/issues/687)).
- TabICL returns the page-locked host memory of its copies between the GPU
  and the host after each fit and prediction, and clears the staging buffers
  upstream keeps on the shared network, so a second model no longer starts
  from the first one's offload
  ([#666](https://github.com/biprateep/lazy-tfm/issues/666)).
- TabICL's differentiable pass fits upstream's encoder and ensemble
  generator again whenever its caller says that the context moves, as the
  adaptive reducer does: the columns kept, the members' column orders and
  the powers of the `"power"` members are then those of a fit on that
  context. It inferred this from whether the context took a gradient, and
  the adaptive reducer's context takes none, so a trained reducer in front
  of TabICL's own recipe was scored with the powers of its columns at step
  0. On the checkpoint, with 200 rows of two image columns, `n_columns=5`
  and 60 steps on a CPU, the best validation CRPS through the pass was
  0.07% (`"joint"`) and 0.53% (`"separate"`) below what `predict` gives on
  the same columns; it is now within 3e-7 of it. For the gradient methods
  of `lazy.interp`, whose context is the fit's, the pass now reads the
  powers fitted at `fit` where it fitted them again on the same context,
  which rounds apart: on the checkpoint, with 100 context rows of 3
  columns, `explain_context`'s values change by a median of 3e-4 of
  themselves, and by at most 0.04 in values of up to 16.
- Causilo's differentiable pass fits upstream's plan of the columns again on
  a context that moves (the columns it retains, their order and ties, and
  each member's signs on them), through upstream's own preparation of a
  fit's context. It kept the fit's: on a seeded random network of Causilo
  1.5, after an affine move of an 80-row context, which changes upstream's
  order of the columns, the pass's means were 4e-4 of the targets' standard
  deviation from those of a fit on the moved context, and are now within
  3e-9; behind an adaptive reducer of 20 steps, the best validation CRPS
  through the pass was 0.01% below what `predict` gives on the same
  columns, and is now within 1e-9 of it.
- A `Tabularizer` with an integer `n_columns` keeps to it when its table
  encodes to fewer columns than it has, as a category of one value does
  under `OneHotEncoder(drop="first")`. The table's width is now its number of
  columns as `remainder` gives them throughout, so such a fit reduces where it
  passed every column, past the budget; for example 13 statistics of a series
  and a table of a number and that category give 14 columns at
  `n_columns=14`, where they gave 15. This changes the output of such fits
  ([#674](https://github.com/biprateep/lazy-tfm/issues/674)).
- A `Tabularizer` reads a column whose values in the context are all equal
  as constant, however its mean rounds. The rounding of a mean grows with
  the rows summed, so such a column could count as varying: a column of 0.1
  in 4,000 rows, beside an encoded category, had a `remainder_scale_` of
  5.6e-15 and counted among the table's varying columns. In
  `reducer="pls"`'s cross-validation, a 0/1 column constant in a fold's
  rows standardized a held-out 1 to about 1e17, so that a table of rare
  0/1 columns kept no column
  ([#662](https://github.com/biprateep/lazy-tfm/issues/662)).
- A `LazyWarning` from a `transform` or `fit_transform` of LAZY's own
  transformers, or from a `LazyPipeline`'s `fit`, points at the caller's
  line, not at the scikit-learn or joblib code that these methods run
  through
  ([#581](https://github.com/biprateep/lazy-tfm/issues/581)).
- Causilo 1.5's differentiable pass gives a finite standardized view of a
  query value whose standardized value overflows float64, as upstream's
  does, where it gave infinity: upstream's logarithmic tail beyond the
  bound, equal to upstream's in float32. In the tests, 1e306 and -1e306 in
  a column of a standard deviation of 2.1e-3 give 713.99 and -714.13. The
  context gradients of the standardized and robust views at such a query
  are finite, where they were `NaN`, except in a constant column with a
  gap whose sum overflows float64: there the standardized view's context
  gradient is `NaN` with or without a far query
  ([#648](https://github.com/biprateep/lazy-tfm/issues/648))
  ([#640](https://github.com/biprateep/lazy-tfm/issues/640)).
- The gradient of a fitted Yeo-Johnson power in the differentiable passes
  of TabICL's and TabFM's `"power"` members is now right where a context
  value equals its column's mean, which it missed by 59% on one tested column
  of tied values
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- TabFM's differentiable pass no longer fails with an `IndexError` when a
  column has no value in the context rows of one level of the hierarchy:
  it drops the column for that level, as upstream's imputer does
  ([#397](https://github.com/biprateep/lazy-tfm/issues/397)).
- A differentiable pass no longer changes later predictions. Each backend's
  shared network is frozen as it loads, not by the first pass, so `predict`
  gives the same values before and after a gradient method or a reducer's
  training. On a CPU a pass moved Causilo 1.0's later predictions by up to
  2e-6 of the targets' standard deviation, and LimiX-2's by 7e-7
  ([#637](https://github.com/biprateep/lazy-tfm/issues/637)).
- The documentation of Causilo 1.0 now says what its `"none"` view does:
  it standardizes each column on the context and compresses it with an
  arcsinh beyond four standard deviations, as every 1.0 view does. It said
  that 1.0's `"none"` applies no normalization and that 1.0 clips no
  outlier.
- Every backend runs on scikit-learn 1.10, in the environment of the other
  backends. `import lazy` restores the private `is_pandas_df` that TabPFN
  imports on `import tabpfn`
  ([PriorLabs/TabPFN#1486](https://github.com/PriorLabs/TabPFN/issues/1486)),
  and LimiX's quantile transformer takes the `sample_weight=None` that
  scikit-learn 1.10's `fit` now passes. A failed first import of TabPFN no
  longer leaves a later fit without `tabpfn.utils`
  ([#627](https://github.com/biprateep/lazy-tfm/issues/627)).
- A quantile transform computes its quantiles as the model expects on any
  release of scikit-learn. scikit-learn 1.10 changed its quantiles from
  numpy's `"linear"` method to `"averaged_inverted_cdf"`, which moved the
  predictions of every recipe with a quantile transform by up to a tenth of
  the target's scale. Each backend now names the method its model expects
  (`quantile_method`, `"linear"` for every model, which reproduces it in
  its own code), and lazy's quantile transforms, and TabPFN's on the CPU,
  take it, so the predictions are bit for bit as on scikit-learn 1.9
  ([#627](https://github.com/biprateep/lazy-tfm/issues/627)).

- The gradient methods of `lazy.interp.explain` refused TabFM and TabICL on
  a GPU by default: in mixed precision a forward pass and `predict` round
  differently, by more than the check that the context is the fitted one
  allowed (1e-3 of the targets' scale; about 1.5e-3 measured for TabICL in
  float16 and 3.8e-3 for TabFM in bfloat16). In mixed precision the check now
  allows 8 unit roundoffs of the model's type, 2^-8 of that scale in float16
  and 2^-5 in bfloat16, and an ensemble its coarsest member's; the
  leave-one-out and exact checks allow the same. A backend names its
  mixed-precision type in `mixed_precision_dtype`
  ([#619](https://github.com/biprateep/lazy-tfm/issues/619)).
- The gradient methods of `lazy.interp.explain` encode a constant context
  once on TabPFN, without autograd, so their memory no longer grows with the
  context's graph: one row's gradient against 3,000 context rows peaks at
  10 GiB on a 16 GB GPU, where 2,000 rows did not fit in 59 GiB. TabPFN v3.5
  keeps the cache under the smoothed ranks of the gradient methods
  ([#616](https://github.com/biprateep/lazy-tfm/issues/616)).
- TabICL, TabFM, LimiX and Kumo now encode a constant context once in their
  differentiable pass, as TabPFN does, so the gradient methods of
  `lazy.interp.explain` and an adapter's training no longer hold the context
  on the graph. On a 16 GB GPU, one row's gradient against 3,000 context rows
  peaks at 13.4 GiB with TabICL, where 1,000 rows did not fit in the GPU's
  memory before; on a table of 10 columns, with GPU memory capped at 13.5 GiB,
  TabFM peaks at 8.3 GiB, LimiX at 8.6 GiB and Kumo at 1.7 GiB against 3,000
  rows, where none fitted 1,000 before. The backward passes of TabFM and LimiX
  recompute one member batch, or one member, at a time. `kv_cache=False` turns
  the cache off on every backend
  ([#568](https://github.com/biprateep/lazy-tfm/issues/568)).
- An adaptive reducer in front of TabICL never trained: a few queries of each
  step fell beyond the tails of its quantile density, so the step's NLL was
  infinite and made no update. Under the new default objective it trains on
  the CRPS. With TabPFN, TabICL or TabFM, a missing item's columns are now
  `NaN` during training, as at prediction, not 0
  ([#613](https://github.com/biprateep/lazy-tfm/issues/613)).
- The gradient methods of `lazy.interp.explain` and `explain_context`
  accept a missing value, `NaN`, in the rows or the context, on TabPFN,
  TabICL and TabFM. The differentiable pass reads it as `predict` does, and
  its attribution is 0. Before, they refused it. On TabPFN, lazy works
  around upstream's differentiable z-normalization, whose statistics a single
  `NaN` made `NaN`; TabICL's and TabFM's pass now fill a missing value with
  its context column's mean, as their `predict` does. The other backends
  still refuse a missing value. A backend states that its pass reads one
  with `differentiable_missing`, and `lazy.testing` checks the claim
  ([#612](https://github.com/biprateep/lazy-tfm/issues/612)).
- The differentiable passes of LimiX and Kumo now read a missing value, `NaN`,
  as their `predict` does, so the gradient methods of `lazy.interp` and an
  adaptive reducer's training take a table with gaps on every backend that has
  a pass; a missing value's gradient is 0. Both networks fill a gap
  themselves. Kumo's pass now standardizes each column over its present values
  and keeps the gap, as upstream's `Standardize` does. With LimiX or Kumo, a
  missing item's columns are now `NaN` during an adaptive reducer's training,
  as at prediction, not 0
  ([#617](https://github.com/biprateep/lazy-tfm/issues/617)).
- A cached dataset file rewritten in place, at its size, within one tick of
  the file system's clock after its checksum was confirmed is checked again.
  Such a file could be read without its checksum
  ([#604](https://github.com/biprateep/lazy-tfm/issues/604)).
- `lazy.interp.explain` with `expand={column: ("elements", ...)}` puts a
  column's items back with their own type. An 8-bit image was rebuilt as
  float, so a pretrained image encoder stretched it as a flux image: the
  attributions of its elements were those of other embeddings, and
  `stretch="context"` refused it. A left-out element of an 8-bit image now
  takes its mean rounded to an integer. The attributions of the elements of
  8-bit images change ([#565](https://github.com/biprateep/lazy-tfm/issues/565)).
- A foundation model fits and predicts outside any `torch.autocast` that the
  caller opened, at the precision `mixed_precision` sets. Under a bfloat16
  autocast, TabPFN's `predict_proba` failed with
  `TypeError: Got unsupported ScalarType BFloat16`, and a fit on CUDA ran its
  float16 autocast in bfloat16
  ([#572](https://github.com/biprateep/lazy-tfm/issues/572)).
- The encoders and the `Tabularizer` run outside any `torch.autocast` that
  the caller opened, the adaptive reducer's training included. Under a
  bfloat16 autocast on a GPU, `image.Pretrained`'s embeddings moved by up to
  0.8 and `text.Pretrained`'s by about 2e-3, and the embedding cache kept
  them ([#594](https://github.com/biprateep/lazy-tfm/issues/594)).
- LimiX sizes its key/value caches from the GPU memory the process may
  still allocate under `torch.cuda.set_per_process_memory_fraction`, where
  it took the whole device's free memory, and counts the memory PyTorch
  holds unused as free. It caches every member or none: when only some
  caches fit, a member run uncached needed memory beside them, and the
  prediction ran out of it. Under a cap of 13.6 GB on a 16 GB GPU, LimiX v2
  on random data with 2,325 context rows of 394 columns ran out of memory; it
  now fits and predicts, with a warning that no member is cached
  ([#664](https://github.com/biprateep/lazy-tfm/issues/664)).

## [0.7.0] - 2026-12-09

A release that explains predictions, reads tables with columns of images,
text and time series, and adds backends. `lazy.interp` attributes a
predicted distribution to features, to source columns and to context rows.
`lazy.Tabularizer` turns columns that are not numbers into features with
frozen pretrained encoders, and `lazy.LazyPipeline` keeps the density methods
at the end of a scikit-learn pipeline. Causilo joins as a backend and Seldon
as an experimental one, and a backend can live in a package of its own.
Every backend passes its checkpoint tests on the GPU of an Apple silicon Mac.
Outputs are unchanged except where an entry under Changed or Fixed says
otherwise, as for TabPFN on tabpfn 10.3. What 0.6 deprecated is removed,
and two defaults that change in 0.8.0 warn now.

### Added

- A sixth backend, Causilo from Nums AI (`LazyModel("causilo")`,
  `lazy.CausiloQuantile`), whose regressor predicts 999 quantiles. It loads
  Causilo 1.5 (`version="v1.5"`, the default) or Causilo 1.0
  (`version="v1.0"`, CPU-friendly), pinned at the revisions causilo 1.5.1
  pins, through the new `causilo` extra, which `all` includes. Both
  releases' weights are non-commercial, as the license notice on first
  download says.
- A seventh backend, Seldon from Neuralk-AI (`LazyModel("seldon")`,
  `lazy.SeldonQuantile`), supported on an experimental basis, whose
  regressor predicts 999 quantiles. It loads Seldon (`version="seldon"`, the
  default) or Seldon-Mini (`version="seldon-mini"`, CPU-friendly) through
  the new `seldon` extra. The extra conflicts with the `kumo` extra, so
  `all` leaves it out, and its gated weights need a Hugging Face login with
  Neuralk's license accepted. Seldon's weights are non-commercial;
  Seldon-Mini's allow internal commercial use.
- A backend can live in a package of its own. The package names the
  backend class in the entry point group `lazy_tfm.backends`, and the class
  declares its pinned weights in the new class attributes `checkpoints` and
  `default_version`; `import lazy` then registers it. A package that fails
  to load or to register is left out with a `LazyWarning`. The new
  `lazy.models.register` registers a backend class from a script or a
  notebook. The new module `lazy.testing` exports the checks that lazy runs
  on its own backends with their real weights, which `backend_checks`
  gives one by one, for pytest. They check the
  registration, scikit-learn's rules for a constructor, the common API, the
  uniform features and gradients through `lazy.interp.explain`. The section
  "A backend in its own package" of the guide to adding a backend shows how.
- `lazy.models.QuantileHead`, `lazy.models.quantile_levels` and
  `lazy.models.target_scaling` are public, for a backend in another package
  whose model predicts quantiles.
- `provenance_` and `Checkpoint.provenance()` record a new key, `plugin`:
  what registered a backend from another package, or `None` for lazy's own.
- `lazy.interp.explain`: which features a model's predicted distributions
  rely on. It attributes a metric of each row's predicted distribution to
  the features, or to groups of columns, by Shapley values, by leaving one
  feature out, by permutation, or by gradients. `metric` names one metric
  or a list of them (`lazy.interp.METRICS`): by default the CDE loss, the
  score that `score` reports, and on request the CRPS, the negative log
  likelihood or the predicted mean. The scores come from the registry that
  `score` and `evaluate` use, and are attributed as minus the score, so
  that a positive value means that the feature improves the prediction;
  the mean has no direction. `Explanation.metrics` records each metric's
  name, units and whether it has a direction, and `table`, `importance`
  and `plot` take a metric's name. Shapley values and `"loco"` remove a
  feature by refitting the model without its column; with no feature at
  all, the model fits on a column of standard normal noise, whose value
  in each row is drawn from `random_state` and the row's position alone.
  With
  `method="auto"`, the default, it leaves one feature out (`"loco"`,
  `p + 1` fits) when a context is given, and permutes without one;
  Shapley values, and the options and error bars that only they have,
  such as `n_permutations`, are asked for by `method="shapley"`. Every
  method scores, by default, on the fitted model's grid: `grid_` of the
  model, or of a pipeline's last step. A model that is not fitted, which
  `exact=True` refits, takes a grid over the targets of the rows and of
  the context. `explain` warns when Shapley values or leave one out would
  fit the model more than 2,048 times. The user guide has a page on it,
  "Interpretability".
- `lazy.interp.explain(method="gradient")` and
  `method="integrated_gradients"`: attributions from gradients of each
  row's metrics through a fitted model's differentiable forward pass,
  with no refit. The first multiplies the gradient by the row's offset from
  a baseline; the second averages the gradient along the path from the
  baseline, in `n_steps` steps (32 by default), so that the attributions
  sum to the statistic at the row minus that at the baseline. `baseline`
  defaults to the mean of `X_context`. The model is a backend, a
  `LazyPipeline` that ends in one, or a `LazyEnsembleModel` that pools
  densities, fitted on numeric columns with no feature transform or clip
  that the backend's own package applies. The transforms that lazy applies
  itself qualify: on a backend that does not implement a transform
  natively, `"power"`, `"quantile"`, `"quantile_uniform"`,
  `"quantile_rtdl"` and `"robust"`, each with or without `"+original"`,
  and the soft clip of `outlier_threshold` on a backend without a clip of
  its own. `transforms=("none",)` and `outlier_threshold=None` always
  qualify.
- The gradient methods on a model that ranks each query value among the
  context's values, TabPFN v3.5 (`"v3.5"` and `"v3.5-fast"`). The rank is
  a step function of the query, whose gradient is zero, so the gradient
  methods attribute a smoothed model, whose ranks of the query values
  replace each step by a normal CDF. The CDF's width is set by each row's
  own path and narrows as `n_steps` grows, so `sum_error` falls with
  `n_steps`, also behind a step before the model, such as a pretrained
  encoder or a nonlinear transform in a `LazyPipeline`: on the test fake
  of a text encoder, `sum_error` is 2.1%, 1.2% and 0.54% of the largest
  gain at 128, 512 and 2,048 steps. `Explanation.smoothing_gap` holds each
  statistic of the smoothed model minus the model's own, at each row, and
  is `None` for other models. `explain` warns when one value fills at
  least a tenth of a column's context rows, where the two differ most.
  `explain_context`'s gradient goes through the exact ranks, and warns
  that it misses what they carry. `predict` keeps the exact ranks.
- Gradients from end to end. The gradient methods of `lazy.interp.explain`
  and `explain_context` run on a backend, a `LazyPipeline` and a
  `LazyEnsembleModel` that pools densities. A gradient passes each step
  that has a forward on torch tensors: the fitted scikit-learn scalers,
  `PowerTransformer`, `QuantileTransformer`, `PCA`, `TruncatedSVD`,
  `SimpleImputer`, `FunctionTransformer` with a numpy function, and
  `Pipeline` and `ColumnTransformer` of these; the `Tabularizer`'s
  reduction; and the classical encoders of images and time series, down
  to the pixels of an image or the values of a series.
  `Explanation.item_values` holds the attribution of each element of such
  an item. A step that a gradient cannot cross is a barrier: attribution
  ends at its output, `explain` warns with the reason, and
  `Explanation.barriers` lists them. Through an ensemble, one backward
  pass from the pooled density gives each member its share. The gradient
  methods read the context through each step's `transform`, and the
  encoders' with their cache, since the context takes no gradient; only
  the explained rows' items are stacked, so a column of items in
  `item_values` is padded to the longest of the explained rows. Through an
  ensemble, the members' attributions to a column of items add up into
  one entry of `item_values` where their elements are the same: those of
  seeded copies of one pipeline, or the numbers of the items themselves,
  such as the pixels of images of one size, which every image encoder
  reads at their places. Where they differ, such as the tokens of two
  networks of text, the column keeps an entry per member,
  `<member>__<column>`.
- A `forward` on the classical encoders of images and time series
  (`lazy.image.Pixels`, `lazy.image.Statistics`, `lazy.time.Statistics` and
  `lazy.time.Spectrum`): their embedding of stacked items as a torch tensor,
  on the autograd graph. Every encoder declares a `gradient_kind`, a barrier
  by default, and may say why in `barrier_reason`.
- Gradients through the pretrained encoders of time series. Every network of
  `lazy.time.Pretrained` but Chronos-T5 has a forward on torch's autograd
  graph, which skips the cache, so `explain` on a pipeline with such an
  encoder attributes to each value of a series. Chronos-T5 reads each value
  as one of a set of tokens, so it is a barrier. Series of other lengths,
  or with missing values, are padded on the left with `NaN`, which the
  forward reads as missing: `Explanation.item_values` then has the length
  of the longest series, and a padded or missing value gets 0. Integrated
  gradients keep a missing value missing along the whole path, and the
  baseline is the mean of the values that the context has. Behind
  augmentations, a column whose items are padded or lack values is a
  barrier.
- Gradients through the pretrained encoders of images. Every network of
  `lazy.image.Pretrained` has a forward on torch's autograd graph, which
  skips the cache, so `explain` on a pipeline with such an encoder
  attributes to each pixel of an image of 8 bits, and to the stretched
  values of an image that is stretched. It runs in passes of at most
  `batch_size` images. A column whose images are stretched is a barrier
  behind augmentations.
- Gradients through the pretrained encoders of text. Every network of
  `lazy.text.Pretrained` has a forward on torch's autograd graph that takes
  the input embeddings of the tokens it reads of each text, padded on the
  right with `NaN`, so `explain` on a pipeline with such an encoder
  attributes to each token. `Explanation.item_values` holds one value per
  token, summed over its input embedding, in the order of `token_spans`,
  which locates each token in the text; `word_values` sums them by word.
  The baseline of a text is its own tokens replaced by the padding token,
  with its special tokens and prefix kept, which therefore get 0. An
  encoder can give such a baseline for its items, and `element_ndim`
  declares an element that is a vector.
- `at=` on `lazy.interp.explain`, for every method, and on
  `explain_context(method="gradient")`: one of the model's stages, whose
  columns are the features. `lazy.interp.stages(model)` lists them:
  `"input"`, the name of each step of a `LazyPipeline` before its model, the
  user's own steps included, and, for each column of items of a `Tabularizer`,
  `"<step>['<column>']"`: the Tabularizer's input with that column's
  embedding, before the reduction, in place of its items, its columns
  named `<column>__<name>`; and `"<step>[*]"`, the encodings: every
  column of items at its embedding, right after the encoders, and the
  tabular columns raw. Shapley values, `"loco"` and `"permutation"` run
  the pipeline to that stage, remove or permute its columns, and run the
  rest. A removal method also takes a step of a pipeline at the end of a
  pipeline, `<pipeline>__<step>`. An ensemble has the input, and the
  stages that all its members have and up to which they are alike: the
  same classes and parameters, seeds aside, and none after a step that
  each member trains through its model, such as an adaptive reducer. At
  another stage that every member has, `explain` raises an error that
  names the two members and the parameter that differ. An `at` that is
  not a stage raises a `ValueError` that lists `interp.stages(model)`.
  `Explanation.stage` records the stage. `explain_context` stops at the
  outputs of a `Tabularizer`'s encoders unless `through_encoders=True`.
- `lazy.interp.explain` makes each source column, a column of the raw
  input, one feature at every stage, whatever its type. At an embedding's
  stage, a column's embedding columns are one feature, named after the
  column; at a `Tabularizer`'s output, so are the reduced columns of each
  column, and a kept column is named after itself; after a step of
  scikit-learn's one-to-one kind, such as a scaler, each column keeps its
  source's name. A gradient method sums an encoder's embedding into its
  column when the gradient stops there. The columns of an adaptive reducer
  mix every input column, the tabular ones included, so each is a feature
  of its own, and `groups` that name a source column there raise an error
  that says no column there belongs to one source, and to group at the
  input or the encodings. At an ensemble's stage, a column of every member
  is one feature. `groups` names features.
- `expand=` on `lazy.interp.explain`, for every method: opens chosen source
  columns into finer features where the stage holds them: `"elements"`, the
  elements of items that are arrays of numbers of one shape, such as the
  pixels of images of one size, or `("elements", patch)`, their patches
  (a tuple of sizes for items of two axes, such as grayscale images);
  `"embedding"`, the columns of an embedding; `"components"`, the reduced
  columns of a `Tabularizer`; and `"column"`, the default. A request that
  the stage cannot satisfy, such as the elements of texts, raises an error
  that says why. A removal method sets a left-out element to its mean over
  the context's items. `Explanation.element_grids` holds, for each column
  opened into elements or patches, its items' shape and its patch, from
  which the plots place each feature.
- `Explanation.levels`: the granularity of each feature (`"column"`,
  `"element"`, `"patch"`, `"embedding"`, `"component"`, `"mixed"` or
  `"group"`), which `importance()` records in its `attrs` and the title of
  `plot_importance` names.
- `Explanation.sources`, the source column of each feature, or a group's
  name; and `Explanation.columns`, the attributions at the column level
  when `expand` opens a column, each source column one feature. For the
  gradient methods it sums each source column's features; for Shapley
  values, leave one out and permutation it is a second run without
  `expand`, which doubles the cost.
- `exact=` on `lazy.interp.explain`, for `"shapley"` and `"loco"`, and
  `Explanation.exact`, which records it and which the caption of
  `plot_importance` states. `exact=False`, the default on a `LazyPipeline`
  at the input, keeps the fitted steps and refits only the model at the
  end on their output, once per coalition: an absent feature's columns
  there are dropped, and a column that an adaptive reducer
  (`reducer="mlp"` or a module) reads goes in as missing, as missing items
  or a tabular column of `NaN`, so no reducer trains. A column of the
  steps' output is left out of a coalition's fit when every source column
  that it reads is absent: a reduced column that mixes sources stays
  while one of them is present. Each refit takes the
  fitted model's seed. The pipeline must be fitted on `X_context`. This
  default holds where every step keeps each output column on one source
  column: a `Tabularizer` whose `remainder` is not a transformer
  (`Tabularizer.keeps_sources`), scikit-learn's scalers and
  `OrdinalEncoder`, and any step with a `keeps_sources` attribute that is
  true. `exact=True` refits the whole pipeline per coalition, and is the
  default behind any other step and on a pipeline that is not fitted, and
  the only mode at a later stage, on a model with no steps and behind an
  ensemble of pipelines with steps. A coalition without a column of items
  refits the `Tabularizer` without that column; one with no column of
  items left reduces the table to `n_columns`, as a Tabularizer with items
  does. `Tabularizer.mixes_columns` says whether its reduced columns mix
  its input columns.
- `lazy.interp.Explanation.sum_error`: how far each row's Shapley values or
  integrated gradients are from summing to `full_values - base_values`.
- `lazy.interp.Explanation.importance(metric=None, signed=True,
  uncertainty=None, n_resamples=2000, seed=0, interval=(0.16, 0.84))`: each
  feature's mean attribution over the explained rows, or with `signed=False`
  its mean absolute attribution, for every metric alike.
  `uncertainty="bootstrap"` adds a percentile interval over resamples of the
  explained rows, in the columns `<metric>_lower` and `<metric>_upper`; the
  table's `attrs` record the metrics, the sign, the interval's source and
  `"n_draws"`. `uncertainty="method"` gives a normal interval with the
  jackknife standard error over `Explanation.draws`, the error of the
  method's own sampling; a method without draws raises an error.
- `Explanation.draws`: each shuffle's attributions for `"permutation"`,
  each antithetic pair's for sampled Shapley values, `n_repeats` or
  `n_permutations / 2` times the memory of `values`, and, for integrated
  gradients of an even `n_steps`, the two interleaved half-step Riemann
  sums, of the odd and of the even steps, at no extra pass. For these,
  `importance(uncertainty="method")` and its plot's error bars give half
  their gap, the Richardson estimate of the Riemann sum's error, not a
  sampling error.
- `Explanation.n_members`: the number of members of the `LazyEnsembleModel`
  at the end of the model that `explain` explained, or `None`. The title of
  `plot_importance` then names the ensemble, as `(ensemble of 2)`.
- `Explanation.row(row)`: the explanation of one explained row, its column
  level included.
- `Explanation.patches(patch)`: for a gradient method, each image column's
  features replaced by its patches, the sums of `item_values` over each
  patch's pixels and channels, at the level `"patch"`, so that
  `importance()` and its bootstrap interval apply to the patches; the
  pixels' sums have no draws, so `uncertainty="method"` does not.
- `lazy.interp.groups_by(model, X, by="modality")`: the source columns of
  each modality, `"tabular"` and each encoder's, such as `"image"`, as
  `explain`'s `groups`; with `by="encoder"`, of each encoder, the same class
  with the same parameters, named such as
  `"text: Pretrained(bge-small-en-v1.5)"`. With `by="encoder"`, the members
  of an ensemble, also one at the end of a pipeline, that read a column
  with different encoders raise an error.
- `lazy.plotting.plot_importance(explanation, metric=None, ...)`, and
  `Explanation.plot(metric=None, kind="bar", ...)`, which calls it: the
  numbers of `importance()` as horizontal bars, one panel per metric, in
  one order of the features, with error bars when `uncertainty` is set.
  The title names the method, the stage, the levels and the sign, each
  panel its metric, and each axis the units. It returns a
  `lazy.plotting.ImportancePlot`: the figure, its axes, the numbers drawn
  and a caption that states what the bars and the error bars are. Each
  metric has its own colour in every figure, from a colour-blind-safe
  palette anchored on the logo's blue, and the axes recede: a hairline
  grid on the values, no frame, and thin error bars without caps. Its text
  is in matplotlib's sans-serif font at its default sizes, whether or not
  `plotting.use_style()` set the serif paper fonts. The panels sit in one
  row, the features labelled once on the left; the defaults are
  `max_features=15`, `hide_zeros=True` and `scale="auto"`, a symmetric log
  scale when one bar is over ten times the next. A symlog axis leaves out a
  decade tick too close to the last one, so that their labels do not
  overlap.
- `plot_importance` draws an explanation with `expand` as a top row of the
  column level and a row per opened column below it, in the order of the
  top row: a heat map of an image's pixels or patches, at the image's
  aspect, bars along a series, or ranked bars of the components or
  dimensions of largest importance, at most `max_expanded`. With
  `example=`, a heat map draws that row's attributions over its own image
  from `items=`. `ImportancePlot.rows` holds the rows' axes. Where an
  image's encoder reads only a window of its pixels, as
  `lazy.image.Pretrained` crops the central square at
  `framing="crop"`, `explain` records the rows and columns it reads in
  `Explanation.crops`, and the captions of `plot_importance` and
  `plot_row` name them: the pixels outside get no attribution.
  `patch=`, for a gradient method, sums the
  attributions to an image's pixels in `Explanation.item_values` into
  patches as it draws (`Explanation.patches`), a heat map row per image
  column. A removal method
  raises an error, since the patch defines its features: give it to
  `explain` as `expand={column: ("elements", patch)}`.
- `kind=`, `highlight=`, `color_by=` and `X=` on `plot_importance` and
  `Explanation.plot`. `kind="bar"` is the default. `kind="violin"` draws
  each feature's attributions over the explained rows as a density,
  estimated in the axis's coordinates so that it is true on a symlog axis,
  with their middle half and their mean; `kind="beeswarm"` draws a dot per
  row. Both apply to the top row and to the rows of an embedding's
  dimensions and a reduction's components; image rows are heat maps of the
  mean. `highlight=` marks one explained row in every kind. With
  `kind="beeswarm"`, `color_by="value"` and `X=` colour each dot by the
  rank of its row's value among the explained rows.
- `lazy.plotting.plot_row` (and `Explanation.plot_row`): a card of one
  explained row's attributions. It sums them over each modality, or each
  given group of columns, into solid bars of what helps, hatched bars of
  what hurts and a tick at the net. Below, a panel per group draws the
  row's image under a heat map, its series as a coloured line, its text's
  tokenizer pieces in shaded boxes and its tabular columns as bars. An
  image column may hold arrays, file paths or Pillow images. `Explanation`
  has `modalities`, each column's encoder modality, and `y`, the explained
  rows' targets, which `explain` fills.
- `lazy.plotting.plot_rows`: a preview of rows of a table, one strip per
  row and one compact cell per column (an image as a thumbnail, a series as
  a sparkline, a text wrapped or cut at `max_text`, a tabular value as
  text), with an optional target, a signed value as a small bar on one
  shared scale, a reference row (`emphasize`, its position in `rows`)
  whose label and equal values are in bold, whose near numbers (within 5%
  of their column's interquartile range over the rows drawn) are in dark
  ink and other values grey, and from whose target each other target's
  difference is printed, and labelled groups of strips. A header wider
  than its cells breaks at an underscore onto two lines. `RowsPlot.axes`
  holds the axes of each cell that draws data (a thumbnail, a sparkline or
  a value's bar) and `None` for a cell of text, whose texts are written on
  one axes laid over the cells.
- `lazy.interp.buildup`: how one row's predicted density and scores change
  as features are added one at a time, from none (the model's marginal
  estimate) to all, with the features and removal of `explain`. By default
  the features follow the bar plot's ranking of their leave-one-covariate-out
  values: the absolute value of their mean over the rows.
  `lazy.plotting.plot_buildup` (and `Buildup.plot`) draws it as a
  ridgeline beside a panel per metric of each step's change in the score.
- `lazy.interp.explain_context`: attributes each row's predicted
  distribution to the rows of the context, as a `ContextExplanation`,
  whose `top(k)` lists each row's `k` most influential context rows, and
  with `X_context` each context row's features beside its attribution. It
  takes the same `metric` as `explain`. `method="gradient"`, the default,
  sums gradient times input over each context row's features, in one
  backward pass per metric and explained row, with no refit;
  `method="loo"` refits the model without each context row, or without
  each of the rows that `rows` picks. `"loo"` takes `exact`, as `explain`
  does: on a fitted `LazyPipeline`, the default `exact=False` keeps the
  fitted steps and refits only the model at the end without each context
  row, and a step that mixes columns can stay as fitted, since a row left
  out leaves every column. An unfitted pipeline refits whole, as
  `exact=True` does. `ContextExplanation` records `exact`, `y_context`,
  `y`, `n_members` (the number of members of an ensemble, which the three
  context plots name in their titles), `modalities` (the modality of
  each column of items that the model's encoders read) and `grid`, the
  grid on which it scored the rows.
- `ContextExplanation.top(sign=...)`: `"absolute"`, the default, ranks the
  context rows by absolute attribution, `"positive"` ranks only those of
  positive attribution, from the largest, and `"negative"` only those of
  negative attribution, from the most negative.
- `ContextExplanation.plot` draws a `ContextExplanation` with
  `lazy.plotting.plot_importance`, its context rows as the features, named
  `context <r> (y=<target>)`: bars, violins or a beeswarm of each context
  row's influence on the explained rows, `max_features` the most
  influential, and `highlight=` an explained row; its titles say
  "influence", as "mean influence". `ContextExplanation` has `importance`
  (with `uncertainty="bootstrap"`) and `as_explanation`, the
  `Explanation` that both read.
- `lazy.plotting.plot_context_density` (and
  `ContextExplanation.plot_density`): one explained row's predicted density
  and its true target, over two lanes of ticks at the targets of the context
  rows that help and hurt it, coloured and sized by influence, the 60 of
  largest influence by default (`max_context=None` for all). It draws the
  density on the explanation's `grid`, or on the model's grid for a
  `ContextExplanation` that keeps none.
- `lazy.plotting.plot_neighbors` (and `ContextExplanation.plot_neighbors`)
  draws through `plot_rows` an explained row and the context rows that
  most help and hurt its score, with their targets and influence; its
  default columns are the columns of items and the explained row's 4
  tabular columns of largest attribution in `explanation=`.
- `lazy.augment`: augmentations as scikit-learn steps, which train nothing
  and have no averaging mode. `Rescale` and `Noise` for any numbers,
  `Dihedral`, `Crop` and `Mask` for images and time series, `TokenDropout`
  and `Truncate` for text, and `ColumnDropout` for tables, which can drop a
  whole data type. A column of a `Tabularizer` takes a list of augmentations
  before its encoder, as `{"cutout": [augment.Dihedral(), "image"]}`, and
  the Tabularizer's `random_state` seeds them. Averaging over views is an
  ensemble of copies of one pipeline: `LazyEnsembleModel` seeds step `j`
  of member `i`, if its `random_state` is still its default, from
  `SeedSequence([random_state, i, j])`. Each augmentation declares its
  gradient kind, so the gradient methods of `lazy.interp` pass all but
  those of text. The "Augmentation" page of the user guide describes them.
- `lazy.LazyPipeline` and `lazy.make_pipeline`: a scikit-learn `Pipeline`
  whose last step is a model and which has every prediction method of the
  model. It has `predict_pdf`, `predict_cdf`, `predict_quantiles`,
  `predict_interval`, `predict_pit`, `predict_distribution` and
  `evaluate`, and its `predict`, `predict_proba` and `score` take `method`
  and `y_grid` as the model's do. It refuses an `X` with no rows, a bad
  `quantiles` or a bad `coverage` before any of its steps runs. Under
  scikit-learn's metadata routing, its methods that predict take no
  metadata, so a search or `cross_validate` given metadata for a
  transformer routes it to `fit` alone.
- `LazyPipeline.name_` and `LazyPipeline.provenance_`: the step names
  joined to the model's `name_` (`"tabularizer+tabpfn:v3.5"`), and the step
  names with the model's `provenance_`.
- `LazyEnsembleModel` accepts a `LazyPipeline` that ends in a model as a
  member, so that one pool combines models that see different views of the
  same table, such as two encoders of a column of items. A pipeline gets the
  table as the ensemble received it, items included; every other member gets
  numbers.
- `weights=` on `LazyEnsembleModel`: one finite, non-negative weight per
  member, normalized at `fit`. The geometric pool raises each member's
  density to its weight, the linear pool mixes the members with these
  weights, and the quantile pool takes the weighted average of their
  quantile functions. The default, `None`, keeps equal weights, and its
  outputs are unchanged. `weights_` and `provenance_` record the weights.
- `max_features`, a parameter of every backend: each ensemble member sees
  its own random subset of the feature columns, the random-subspace method
  of scikit-learn's `BaggingRegressor`. An int is a count and a float a
  fraction in (0, 1], rounded to the nearest count as `bag_size` is; the
  default, `None`, keeps every column, so no prediction changes. A member
  with a subset runs alone, its transform fitted on its own columns, and
  its categorical columns follow it. `provenance_` records the number of
  columns each member keeps as `feature_columns`, `None` for all of them.
- `native_feature_shuffle`, a class attribute of `ContextEnsembleEstimator`
  for authors of a backend: a model that sets it shuffles the columns of a
  member that runs on its own, which the base class otherwise permutes.
  LimiX-2 sets it. No output changes.
- Categorical columns. Every model takes `categorical_features`, as
  scikit-learn's `HistGradientBoostingRegressor` does: `"from_dtype"`, the
  default, marks the columns of pandas' `category` type that are not
  ordered, and column names, positions or a boolean mask mark others. A
  column of pandas' ordered `category` type that is not marked is read as
  the codes of its categories, numbers in their order. A fitted model
  records `is_categorical_` and `categories_`, and a category that the
  context did not hold is read as missing. TabPFN and Kumo Tabular encode
  the marked columns as they were trained to; TabICL, TabFM and LimiX-2
  read their codes as numbers, and declare so in the backend attribute
  `native_categorical`. TabFM's own encoding scored worse than its codes
  on 25 of 38 datasets, by a median of 0.44% in CRPS. A table with a
  column of text categories fits. `lazy.interp` keeps each column's type
  through its refits.
- TabPFN's `provenance_` records `MAX_UNIQUE_FOR_CATEGORICAL_FEATURES` in
  its `inference_config`: 30 up to v3 and 1,000,000 on v3.5, as each
  checkpoint stores it. Up to v3, a categorical column with more categories
  is read as numbers.
- `lazy.metrics.density_scorer`: a scikit-learn scorer for the CDE loss, the
  CRPS or the NLL of the predicted densities, for `GridSearchCV`,
  `cross_val_score` and `permutation_importance`. It computes only the
  score it returns, and needs a lazy model or a `LazyPipeline`: any other
  estimator raises `TypeError`.
- `lazy.base.default_grid`: the grid a model without a native grid answers
  on, for targets between two values.
- `lazy.encoders`: the contract for encoders, the transformers that turn a
  column of items which are not table cells (images, text, time series)
  into numeric columns. `BaseEncoder` reads the column, encodes it in
  batches, gives a missing item a row of `NaN` and names the output
  columns; `register`, `list_encoders` and `get_encoder` file encoders by
  name. With `cache` set, an encoder files each item's embedding on disk,
  under `embeddings/v1` in the `lazy` data directory, and
  `clear_embedding_cache` empties it.
- Classical encoders, which need no download: `lazy.time.Statistics` and
  `lazy.time.Spectrum` for time series, `lazy.image.Statistics` and
  `lazy.image.Pixels` for images (arrays, files or Pillow images), and
  `lazy.text.Statistics` and `lazy.text.Hashing` for text.
  `lazy.encoders.get_encoder` builds each by name, such as
  `"time_statistics"`. The user guide has a page on them, "Encoders".
  `pillow`, which `matplotlib` already installs, is a declared dependency.
- Pretrained encoders, the defaults of their modalities:
  `lazy.text.Pretrained`, `lazy.image.Pretrained` and `lazy.time.Pretrained`.
  Each runs one of several frozen networks, which `model` names: E5-small-v2
  (the default), BGE-small-en-v1.5, all-MiniLM-L6-v2, GTE-ModernBERT-base
  and Qwen3-Embedding-0.6B for text;
  DINOv2-small with registers (the default), DINOv2-large, SigLIP 2 base,
  CLIP ViT-B/16 and Zoobot ConvNeXt-Nano (for images of galaxies) for
  images; Chronos-T5-tiny (the default), Chronos-T5-mini, Chronos-T5-small,
  Chronos-Bolt-small, Chronos-2, TimesFM-2.5-200M, TimesFM-2.0-500M,
  TimesFM-3.0 and TiRex for time series. `lazy.list_versions` with the
  modality lists their `model=` names. Published evaluations chose them;
  the "Encoders" page of the user guide gives the evidence. Each network's
  weights are pinned to a commit on the Hugging Face Hub in
  `lazy.encoders.CHECKPOINTS`; they need the new `encoders` extra, which
  installs `transformers`, `chronos-forecasting`, `timm` (for Zoobot) and
  `timesfm`, download on
  first use with a `LicenseWarning`, and cache their embeddings by
  default. `lazy.get_checkpoint`, `lazy.download_checkpoint`,
  `lazy.list_versions`, `lazy download` and `lazy models` take a modality
  and a network, such as `"text"` or `"image:dinov2-large"`.
  `lazy.models.Checkpoint` has `page`, the docs page that its download
  notice points to.
- A pretrained encoder may run a network whose licence restricts
  commercial use, as a backend may: TimesFM-3.0's licence is
  non-commercial, and TiRex's (the NXAI Community License) requires a
  commercial licence from NXAI above an annual revenue of €100 million.
  Their first download warns with a `LicenseWarning` that asks you to read
  the licence, and the table of networks in the docs states whether each
  allows commercial use. Each default network allows commercial use. TiRex
  needs the `tirex` extra, which installs `tirex-ts`: its code is under
  the NXAI Community License too, so neither `encoders` nor `all` installs
  it.
- `lazy.image.Pretrained` runs its preprocessing in torch, in float64, with
  the settings of each network's processor pinned in lazy: Pillow's
  resampling weights, the crop, the scale and the normalization. It rounds
  neither the resized image nor the stretch of an image that is not 8-bit
  to 8 bits.
- `framing=` on `lazy.image.Pretrained`: how an image fills the network's
  square input. `"crop"`, the default, is the network's own preprocessing.
  `"pad"` resizes the longer side to the square and pads the rest with the
  mean colour; `"native"` keeps the aspect ratio and runs the network at
  the image's own shape, with its position embeddings interpolated. Both
  keep every pixel, and a gradient reaches each of them.
- `lazy.text.Pretrained(max_batch_tokens=32768)`: the most tokens, padding
  included, in one forward pass. A batch that would exceed it is split into
  passes, so that a few long texts do not exhaust a GPU's memory; the
  embeddings of a split batch agree with those of one pass up to float
  rounding. At the default `batch_size=64`, no batch of the networks that
  read 512 tokens is split; a batch of `gte-modernbert-base` or
  `Qwen3-Embedding-0.6B` with texts longer than 512 tokens may be.
- MulTaBench's 40 regression datasets, tables with columns of text or
  images, load by name through `lazy.datasets.load_dataset`, as
  `"multabench_<name>"`, each pinned to a commit on the Hugging Face Hub.
  `split=True` gives MulTaBench's own split, chosen by `fold` and `size`. An
  image column holds the paths of the extracted images, and the new
  `Dataset.modalities` names the columns of text and images, ready for
  `lazy.Tabularizer`. They need the new `multabench` extra, which installs
  pyarrow.
- `load_dataset("plasticc_ddf")`: PLAsTiCC's simulated LSST light curves of
  the 32,699 extragalactic objects in the Deep Drilling Fields, with the true
  redshift as the target. Each band's fluxes are a column of time series,
  which `Dataset.modalities` maps to `"time"` for `lazy.Tabularizer`. The
  parsed table is cached, so only the first load parses the files.
- `lazy.Tabularizer`: the step before a model for a table with columns of
  images, texts or time series. It encodes each such column with the
  encoder that a modality, a name or an object gives. The embeddings and
  the other columns, which form one more source, the table, share one
  budget of `n_columns` columns (default 120), the width of the whole
  output, whatever the number of columns of items. Each source gets
  principal components of its own, fitted on the context, and the
  components that explain the most weighted variance are kept, every
  embedding its first at least, and the table its first if there is room.
  `weights="equal"` (the default) counts every source the same, `None`
  counts every standardized column the same, and a list gives each
  embedding, then the table, its total variance. Each reduced column
  belongs to one source, so a missing item is `NaN` in its own columns
  alone. The table's columns, as `remainder` gives them, are standardized
  with the mean and standard deviation of their finite values, a missing
  or infinite value read as the mean. A column of the table that is not
  numeric, such as a category, joins the table through
  `categorical_encoder`, by default a one-hot encoder fitted per column
  that groups the categories of less than 1% of the rows, and unseen ones,
  as one; its `k > 1` columns are each scaled by `1 / sqrt(k - 1)` after
  standardizing, so that it counts as one column. Sources with no more
  than `n_columns` columns between them, or `n_columns=None`, pass
  unchanged, a category included, for the model to read as one. A table
  with no column that varies takes no column of the budget, and a column
  of items named `"table"` is refused beside a reduced table, whose names
  it would take. It returns a DataFrame whose columns carry their names,
  such as `notes__pc0` and `table__pc0`. It reduces with LAPACK's `gesvd`
  driver when `gesdd`, the default, fails to converge. A fitted
  `Tabularizer` records the modality of each column of items
  (`modalities_`), the columns of each embedding (`embedding_names_`),
  what each output column reads (`sources_`) and the table's place among
  the sources (`table_block_`).
  `lazy.encoders.get_encoder` also takes a modality, `"image"`, `"text"` or
  `"time"`, for its default encoder.
- An adaptive reducer for `lazy.Tabularizer`, opt-in since it trains
  weights: `reducer="mlp"`, a `torch.nn.Module`, or a
  `lazy.encoders.AdaptiveReducer`, which holds the settings. The network
  reads the whole standardized embeddings, the standardized columns of
  the table and a mask of the items a row has. It gives every column the
  model reads, `n_columns` at most: the `"mlp"` network gives the
  principal components kept, of the embeddings and of the table, each
  plus a residual MLP whose output layer starts at zero, so that step 0
  is PCA; a module gives `embedding__z0` onwards. Training drops items at
  random (`block_dropout`), so that it maps a row that lacks an item.
  `LazyPipeline.fit` trains it through the model that follows: Adam lowers
  the NLL of training queries given support rows, both mapped, through the
  forward of each later step and the model's differentiable forward pass.
  The step with the lowest validation NLL is kept, step 0 (PCA) included,
  and recorded in the Tabularizer's `history_` and `best_step_`. Such a fit
  checks `y` before any training, encodes each item of the context once,
  and, unless it is given fit parameters, fits the model once, after the
  training. A step of any class can ask `LazyPipeline.fit` to train it
  this way, by declaring `trains_through_model` and implementing
  `_fit_through`. The "Adaptive reducer" page of the user guide gives the
  equations.
- The user guide opens with a page of design principles: frozen
  pretrained models, scikit-learn's API and tools first, and methods that
  need no training before any that do.
- TabFM v1.1 (`TabFMHistogram(version="v1.1")`, or
  `LazyModel("tabfm", version="v1.1")`): Google's
  `google/tabfm-1.1.0-pytorch` checkpoint, the same architecture as v1.0 at
  half the embedding width, with 410 million parameters rather than 1.64
  billion, stored in bfloat16 (about 820 MB to download). Its weights are
  under the TabFM Non-Commercial License v1.0, as v1.0's are. It runs with
  v1.0's settings. v1.0 stays the default.

### Changed

- Every backend passes its checkpoint tests on the GPU of an Apple silicon
  Mac with macOS 27.2.1, Kumo Tabular on the GPU included, and the hardware
  guide's Apple table is measured again there with this release's packages,
  with rows for Causilo and Seldon. On that GPU, TabPFN's repeated
  predictions differ by up to 2e-9 of a row's range.
- Three deprecations of 0.6 are now errors, as scikit-learn raises them:
  `lazy.is_cached` raises `lazy.UnknownNameError` for an unknown backend or
  version, features given as an array or list of strings that hold numbers
  raise `ValueError`, and column names that mix strings with other types
  raise `TypeError`.
- Downloading gated weights without access raises `PermissionError`, which
  says how to get access, in place of Hugging Face's `GatedRepoError` (both
  are an `OSError`), also when part of the snapshot is cached.
- Kumo Tabular refuses a `structured-data-models` older than 0.3, such as
  the 0.2.1 that the `seldon` extra installs, with an `ImportError` that
  names the conflict.
- `lazy setup`, and a uv checkout, install TabFM's repository build at
  commit dc64ff2 instead of fbb6655. The commits between them change only
  upstream's README, so predictions do not change.
- LimiX-2 runs LimiX's source at commit 2fb28fb, which lazy downloads in
  place of commit 516bf39, and `provenance_["source_commit"]` records it.
  The densities are the same, bit for bit, on a CPU and on a CUDA GPU.
  lazy finds LimiX's code under `ldm_limix/`, where LimiX now keeps it, or
  at the top level of an older checkout, and finds an installed
  distribution under LimiX's new name, `ldm-limix`, as well as `LimiX`.
- A row of a `HistogramDistribution` with no mass is a uniform density over
  its buckets, as `Grid.normalize` makes a row with no mass: each bucket's
  probability is its share of the total width. It was uniform in
  probability, the same in every bucket of positive width. The two differ
  only on buckets of unequal widths.
- `predict`, `predict_proba`, `predict_pdf`, `predict_cdf`,
  `predict_quantiles`, `predict_interval`, `predict_pit` and
  `predict_distribution` raise `ValueError` for an `X` with no rows, before
  they run the model, as `fit`, `score` and `evaluate` do. They warned with a
  `FutureWarning` and returned empty results in 0.6.
- LimiX-2 without `triton` on a CUDA device raises a `ValueError`, as the
  other backends do for a device they cannot use, not a `RuntimeError`. The
  check runs when the device is resolved, at fit and at unpickling, before
  any weights load. Under `device="auto"`, it moves the model to the CPU
  with a `PerformanceWarning`, as it does for them. A model pickled with
  an explicit CUDA device no longer loads on a machine without `triton`.
- `LazyEnsembleModel` pools a member whose histogram lies on the pooling grid,
  such as a nested `LazyEnsembleModel` with the same `pool_bins`, from that
  histogram's own masses, without the cumulative sums of its CDF. Its pooled
  densities move by float rounding, which keeps the precision of small bins,
  and the geometric and linear pools of such a member run faster.
- A pandas `category` column whose categories are numbers was read as those
  numbers. If it is not ordered, it is now categorical, as
  `categorical_features="from_dtype"` says; pass `categorical_features=None`
  for the earlier reading. If it is ordered, it is now read as the codes of
  its categories, 0 to k - 1. Either changes the predictions for such a
  table.
- The error for a column that is neither numeric nor categorical names the
  kind of column and says how to convert it.
- Under an explicit `transforms`, TabPFN's `provenance_` records its
  version's own encoding of categories as each preprocessor's
  `categorical_name`, not `"numeric"`. Numeric tables predict as before.
- `lazy.models.registry.register` refuses a backend whose constructor has a
  parameter without a default, since `cls()` could not build it. The five
  backends that ship are unaffected.
- The weights of `MixtureDistribution` and `QuantileDistribution.average`
  share the check of `LazyEnsembleModel`'s `weights`, so input that is not
  numeric raises `ValueError` there, not `TypeError`.
- `array-api-compat` 1.14 or later is a new dependency. The densities on a
  grid, the means and the grid metrics run one implementation for numpy
  arrays and torch tensors, so that a gradient can pass through them. Their
  numpy results are unchanged, bit for bit.
- The "Feature importance" tutorial uses `lazy.interp`: permutation
  importance, Shapley values by refit, integrated gradients and the context
  rows behind a prediction, for the CRPS, the NLL and the mean, which it asks
  for with `metric`. It no longer needs the `shap` package.
- Each package that computes a prediction now requires the release that
  lazy tests, below its next minor release, so an install runs what CI
  ran: `tabpfn>=10.3.0,<10.4`, `tabicl>=2.2.1,<2.3`,
  `tabfm[pytorch]>=1.0.1,<1.1` and, for LimiX-2, `kditransform>=1.2.0,<1.3`.
  The encoders' networks are bounded the same way. tabpfn 9.0 and 9.1,
  allowed before, rank values outside the context's range unlike 9.2.
- TabICL runs on tabicl 2.2.1, which fits faster on many columns. Its
  predictions are unchanged, bit for bit. On a GPU that shares memory with
  the host, tabicl 2.2.1 limits PyTorch's memory during inference; lazy
  hands it the CUDA device with its index, which that limit needs.
- Kumo Tabular runs on `structured-data-models` 0.3, and the `kumo` extra
  requires `structured-data-models>=0.3.0,<0.4`. The recipe names the
  clips that 0.3 renamed: the robust transform's soft clip at 3 is
  `Clip(-3, 3, method="saturate")`, and the outlier clip is
  `ClipSigma(method="log")`, since 0.3 made a hard clip the default.
  Outputs are unchanged.
- TabPFN runs on tabpfn 10.3 (`tabpfn>=10.3.0,<10.4`), which changes the
  densities of every version whose recipe uses `safepower` (all but v2.6).
  Its `safepower` target transform now standardizes the target before the
  Yeo-Johnson transform, and from tabpfn 10.3 `safepower` no longer turns a
  column far from zero, such as a year, into a constant. On six datasets,
  v3.5 and v3.5-fast move a density by at most 1% of its peak, and v2 by as
  much as its peak, with a CRPS 8% lower on California housing; v2.6 is
  unchanged. The recipe pins the four new settings that can change a
  prediction, as the checkpoints store them: `REGRESSION_TARGET_SIGN_FLIP`
  and each preprocessor's `random_sign_flip_numericals` off,
  `REGRESSION_READOUT="default"` and `SAMPLE_WEIGHT_MODE=None`, and
  `provenance_["inference_config"]` records them.

### Deprecated

- Two defaults change in 0.8.0, and each now warns with a `FutureWarning`
  when its argument is left out. The warning names the argument and how to
  keep today's behaviour. Passing the argument gives no warning.
  - The point estimate changes from `"mode"` to `"median"`. This covers
    `predict(method=)` of every model, `evaluate(method=)`,
    `metrics.summarize(point=)`, `metrics.evaluate_grid_pdfs(point=)` and
    `lazy.plotting.diagnostic_panel(point=)`. Pass `method="mode"` (or
    `point="mode"`) to keep the mode. scikit-learn's own tools, such as
    `cross_val_predict`, call `predict(X)` and cannot pass `method`.
  - `Grid(...)`, `Grid.linear` and `Grid.from_edges` change their default
    `normalization` from `"trapezoid"` to `"histogram"`. Pass
    `normalization="trapezoid"` to keep the trapezoid rule. The default grids
    of the models are histogram grids already, so they do not change.
    `Grid.from_centers`, and so a `y_grid` given as an array such as
    `np.linspace(...)`, `lazy.base.default_grid` and
    `lazy.datasets.DC1_GRID`, stay trapezoid in 0.8.0.

### Removed

- What 0.6 deprecated for removal in 0.7.0 is gone:
  - `lazy setup kumo`, with the `requested` argument of the backends'
    `setup` hook and `lazy.models.kumo.REPOSITORY_BUILD`. The `kumo` extra
    installs `structured-data-models`, and `lazy setup kumo` now does
    nothing, as for any backend with nothing to finish.
  - `Grid.rebin` and `Grid.from_quantiles`.
    `HistogramDistribution(edges, probs).on_grid(grid)` and
    `QuantileDistribution(levels, values).on_grid(grid)` replace them.
  - The `bin_edges` argument of the `lazy.metrics` functions. Pass
    `lazy.Grid.from_edges(bin_edges, normalization="histogram")` as the
    grid. The plots of `lazy.plotting` keep their `bin_edges`.
  - `lazy.plotting.style.better_step`, `stacked_hist`, `running_median`,
    `side_colorbar` and `grid_figsize`, with `lazy.plotting.grid_figsize`.
- `TabFMHistogram` no longer takes `prior_shift`, and `lazy.models.tabfm`
  no longer exports `prior_shift_em` or sets the fitted attribute
  `bin_prior_`. The label-shift correction ran on TabFM alone, and it made
  a row's answer depend on the other rows predicted with it, so `predict`
  and `predict_proba` could disagree. Passing `prior_shift` is now a
  `TypeError`, and unpickling a model fitted with `prior_shift="em"` raises
  a `ValueError` rather than predicting without the correction. Predictions
  with the default, `prior_shift=None`, are unchanged. A correction that
  every backend shares is planned in
  [#300](https://github.com/biprateep/lazy-tfm/issues/300).
- The backend contract on `ContextEnsembleEstimator` is smaller, for authors
  of a backend. The class attribute `exact_chunking`, which no backend set to
  `True`, is gone: every backend's chunking is checked to float rounding. The
  class attribute `member_trim_fraction` is gone too; a backend that trims
  its members overrides `_member_trim_fraction`, as Kumo Tabular did
  already. Registering a backend that still sets either attribute fails
  with a message that names the replacement. No output changes.

### Fixed

- `lazy.interp.explain` with a removal method and `exact=True` on a
  pipeline with a step that selects columns by name raises an error that
  names the cause and the remedies (`method="permutation"`, or a callable
  column selector), in place of scikit-learn's
  "Some column names are not columns of the dataframe".
- `predict_quantiles` checks `quantiles` before it runs anything, and its
  `ValueError` names `quantiles`. Before, the check ran after the first
  chunk's forward pass and named `levels`. The same check, now shared by
  `Distribution.ppf` and `metrics.pinball_loss`, refuses `NaN`.
- A `Grid` that is copied, cloned or unpickled keeps its edges read-only, as
  a `Grid` that the constructor builds does. Pickles hold the same data as
  before, and pickles of earlier releases load read-only.
- A model pickled before a backend parameter existed takes its default when
  loaded, so `get_params` and `clone` work on it.
- A negative `random_state` works with `bag_size`, where numpy refused it.
- A `Tabularizer` keeps no principal component that its context spans only by
  rounding. Each source keeps the components whose singular value exceeds the
  largest times the source's width times the machine epsilon of its
  precision: float32 for a pretrained encoder, float64 for a classical encoder
  and the table. A column whose standard deviation is at most 10 epsilons of
  its mean is constant, and is no longer standardized to unit variance. A
  column of the table in small units, such as fluxes near 1e-17, is no longer
  read as constant. Before, a source of lower rank than `n_columns` filled the
  rest with columns of float noise, which a model that ranks its inputs, such
  as TabPFN v3.5, reads as signal. Such a `Tabularizer` now gives fewer
  columns than `n_columns`, with a `LazyWarning`, so its pipeline's
  predictions change. A constant source keeps one constant column, where it
  kept up to `n_columns`. A source of full rank keeps the same components, to
  float rounding.

## [0.6.3] - 2026-12-07

A release that restores Kumo Tabular on a fresh install. Outputs are
unchanged.

### Fixed

- Kumo Tabular fits again on a fresh install. `structured-data-models`
  0.3.0 removed `ClipSoft`, which Kumo's recipe uses, so `lazy-tfm[kumo]`
  now requires a version below 0.3.

## [0.6.2] - 2026-11-15

A release that decides from the macOS version whether Kumo Tabular runs on
an Apple GPU. Outputs on CUDA and the CPU are unchanged.

### Changed

- Kumo Tabular decides whether it can run on an Apple GPU from the macOS
  version, instead of from a matrix product it ran on the GPU. From macOS
  26.6.2 it runs there; before that, `device="auto"` runs it on the CPU with
  a `PerformanceWarning`, and `device="mps"` raises a `ValueError`. MPS on
  macOS 26.0.1 gave Kumo Tabular wrong predictions, and on macOS 26.6.2 it
  gave the CPU's. A Mac before macOS 26.6.2 whose GPU passed the old check
  now runs Kumo Tabular on the CPU.

## [0.6.1] - 2026-11-14

A release that runs the models on the GPU of an Apple silicon Mac and
lets `device="auto"` choose it. Outputs on CUDA and the CPU are
unchanged; on a Mac, `device="auto"` now runs on the GPU, whose outputs
differ from the CPU's by float32 rounding.

### Changed

- `device="auto"` now chooses CUDA, then Apple's MPS, then the CPU. On an
  Apple silicon Mac a model therefore runs on its GPU by default, and its
  outputs there differ from the CPU's by float32 rounding.
- A model whose settings cannot run on the GPU that `device="auto"` finds now
  runs on the CPU with a `PerformanceWarning` that gives the reason, and
  naming that GPU outright raises a `ValueError` before the checkpoint loads.
  This covers TabPFN's `kv_cache="fp8"` on MPS, which has no float8, and Kumo
  Tabular on a Mac whose MPS writes wrong matrix products into strided views.
- Kumo Tabular now runs on `device="mps"` where that check passes, instead of
  always raising a `ValueError`. MPS has no float64, so there its features
  reach upstream in float32 and its recipe runs in float32, as upstream's own
  `Cast` does on MPS. Outputs on CUDA and the CPU are unchanged.

### Fixed

- TabPFN now predicts on `device="mps"`. The bucket softmax ran in float64 on
  the device, which MPS lacks, so every prediction raised a `TypeError`.
  Outputs on CUDA and the CPU are unchanged.
- TabFM now predicts on `device="mps"`. Its streamed prediction moved float64
  arrays to the device before casting them, which MPS refuses. Outputs on CUDA
  and the CPU are unchanged.
- On `device="mps"`, `lazy.clear_model_cache()` now returns the memory of the
  dropped networks, TabFM's streamed prediction empties the MPS cache between
  member batches, and LimiX-2 sizes its key/value caches within the GPU's
  recommended memory instead of without a limit.

## [0.6.0] - 2026-11-07

A release that makes each module simpler and faster, and predictions safe
to run from several threads. Outputs are unchanged except where an entry
under Changed or Fixed says otherwise, as for LimiX-2 and Kumo Tabular on a
GPU and for a constant target. Several names and behaviours are deprecated
and change in 0.7.0; each warns with a `FutureWarning` now.

### Added

- `Checkpoint`, the record that `lazy.get_checkpoint` returns, is now
  exported from `lazy` and `lazy.models` and documented in the API
  reference. The page of each package with an `__all__` (`lazy`,
  `lazy.models` and `lazy.plotting`) lists the names it exports, and the
  reference builds with no unresolved cross-reference.
- `lazy.LazyWarning`, a `UserWarning` that is the base of lazy's own
  warning classes, and `lazy.GridCoverageWarning`, issued when densities are
  renormalized because the native grid misses part of their probability.
  `lazy.ImportNameWarning`, `lazy.LimiXSourceWarning` and
  `lazy.TabFMPerformanceWarning` are now exported from `lazy`.
- `lazy.UnknownNameError`, the error for an unknown backend name or model
  version. It is both a `KeyError` and a `ValueError`, so existing `except`
  clauses still catch it, and its message names the valid choices.
- `lazy models` lists every pinned checkpoint, its default version and
  whether it is cached, and `lazy download NAME[:VERSION]` downloads the
  weights of the checkpoints named, with the license notice, so the cache
  can be warmed from the command line.
- The first download of every model's weights issues a
  `lazy.LicenseWarning`. It names the license, which using the weights
  accepts, and asks that the model be cited as well as LAZY, with a link to
  the model's docs page, which lists its references.
- Each pinned checkpoint has a `commercial_use` flag, which says whether the
  license of its weights allows commercial use. `lazy models` and the docs'
  table of the models show it.
- The package is marked typed (`py.typed`), so type checkers read its
  annotations.
- The source distribution includes the tests and the docs pages they read.
- `lazy.metrics.grid_point_estimate` computes one point estimate, where
  `grid_point_estimates` computes all four. `predict`, `evaluate`,
  `evaluate_grid_pdfs` and `summarize` now compute only the one they return,
  with the same results to the bit.
- `lazy.metrics.per_object_metrics` returns the CDE terms, PIT values, CRPS
  and NLL of each row from one normalization, where `per_object_scores`,
  `per_object_crps` and `per_object_nll` normalize once each. `evaluate`
  uses it, with the same results to the bit.
- The user guide has four new pages: a glossary, how the models work with
  scikit-learn's tools, saving and loading a fitted model, and every warning
  that lazy issues. The scaling page states how `n_jobs` uses the model cache
  and the GPU, and how `chunk_size` multiplies the cost of the context when
  `kv_cache=False`.
- Each tutorial page notes when its notebook may not match the source
  shown, and, once the notebook is re-executed, the lazy version and commit
  it ran on. The docs of a
  release show the notebooks executed for it, a fork's docs build fetches
  the notebooks from `biprateep/lazy-tfm`, and an offline local build shows
  the tutorials without outputs instead of failing.
- The user guide has a page that compares LAZY with each model's own
  package, TabTune and AutoGluon-Tabular, and says when to use each instead.
- The user guide has four concept figures, drawn by
  `docs/figures/make_figures.py` without a model: the point estimates of a
  bimodal density, the three pools of an ensemble, chunks and bags of the
  context, and a grid that ends inside a distribution.
- LimiX-2 runs without `triton`, so on a CPU it runs on macOS and Windows
  too. LimiX imports `triton` but runs its kernels only on CUDA, so without
  `triton` lazy gives that import a stand-in. Without `triton`, a CUDA
  device raises a `RuntimeError` when the network loads. Linux results are
  unchanged.

### Changed

- On Windows, the default cache of datasets and LimiX's source is
  `%LOCALAPPDATA%\lazy-tfm`, the platform's usual place for caches,
  instead of `~/.cache/lazy-tfm`. Files cached in the old folder are not
  read: lazy downloads them again, unless `LAZY_DATA_HOME` names the old
  folder. Otherwise the old folder, up to about 1 GB with DC1, can be
  deleted. `XDG_CACHE_HOME`, when set, still decides the folder on every
  platform. Weights are unaffected; they stay in the Hugging Face cache.
- Under scikit-learn's metadata routing, `y_grid` is no longer metadata.
  Once requested with `set_score_request(y_grid=True)`, a grid with as many
  values as the rows given to a router such as `cross_validate` was split
  between the folds, so each fold was scored on part of the grid. A grid
  passed through a router now raises `TypeError`, whatever its length; set
  `y_grid` in the constructor instead. The models no longer have
  `set_predict_proba_request` or `set_score_request`, so calling either
  raises `AttributeError`. `set_predict_request` remains, for `method`.
- LimiX-2 on a GPU draws its feature positional embedding as on a CPU, with
  a CPU generator seeded per member, and moves it to the GPU. LAZY drew it
  with a GPU generator, which gives another stream for the same seed, so the
  same `random_state` gave different densities on the two devices. Densities
  on a GPU change; on a CPU they are unchanged.
- A constant target, every training value the same, now gets a point mass
  at that value on every backend, as scikit-learn's regressors answer it,
  and no network runs. Its quantiles, intervals and point estimates are the
  value, `predict_proba` puts all of the probability in the grid bin that
  holds it, and the native grid has three bins centred on it.
  `LazyEnsembleModel` gives the same point mass under every pooling.
  Before, the backends disagreed: LimiX-2 raised `ValueError` at `y = 0.3`
  and gave quantiles 1.4 units wide at `y = 7.0`, TabICL gave quantiles
  0.04 units wide, and TabPFN and TabFM gave one narrow bucket or bin. The
  fitted model's `constant_target_` records the value. On a backend,
  `provenance_` then holds only `backend`, `version` and
  `constant_target`. Results for any other target are unchanged, and so
  are the golden densities.
- The documentation uses the PyData Sphinx theme, which has a dark mode,
  and the favicon comes as an SVG and as PNG files of 64 and 180 pixels.
  A new brand page lists the spellings of the name, the logo files and the
  colors. Prose spells the project LAZY.
- The package metadata lists both authors, as `CITATION.cff` does. Its
  summary and keywords describe conditional density estimation in general,
  with photometric redshifts and astronomy as one use.
- Kumo Tabular draws its members' random sign flips and column shuffles on a
  CPU generator on every device, and moves them to the device, so a CPU and a
  GPU give the same ensemble for the same `random_state`. NVIDIA's package
  draws them on the device, where the two give different draws
  (NVIDIA/structured-data-models#1339). CPU results are unchanged, and so
  are the golden densities. On a GPU, results change for the same seed: on
  50 `california_housing` rows, the quantiles moved by up to 0.28 of a row's
  5% to 95% range, and now agree with the CPU's to 6.6e-6. A Kumo model
  saved before this release still draws on the device it runs on, so it
  repeats its answers on the same kind of device.
- A pickled TabICL model no longer holds its key/value caches; its first
  prediction after unpickling records them again, with the same results to
  the bit. Kumo Tabular and LimiX already left theirs out; all three now do
  it the same way, and an unpickled LimiX model with one member group has
  `regressor_` again. With 2 members and 3 features on a 4-core Xeon CPU
  (2.8 GHz, 4 torch threads, torch 2.14.0, tabicl 2.2.0), a pickle of 300
  context rows fell from 35.06 MB to 0.04 MB under `kv_cache=True` and from
  6.78 MB to 0.04 MB under `"repr"`; of 1,200 rows, from 123.60 MB and
  10.54 MB to 0.11 MB. Loading it in a fresh process and predicting 200 rows
  took 3.92 s instead of 3.54 s at 300 rows, and 4.71 s instead of 3.73 s
  at 1,200 rows, under `kv_cache=True` (medians of 3 interleaved runs).
  A `copy.deepcopy` also leaves the caches out and rebuilds them on first
  use. Pickles of earlier versions still load, with the caches they hold.
- A pickled TabPFN model no longer holds its network. Unpickling reattaches
  the network, so it needs the pinned checkpoint on that machine: it is
  downloaded through the hub if missing, and `lazy download` fetches it in
  advance. A pickle made by this version does not load in earlier versions
  of lazy; pickles made by earlier versions still load. A v3.5 model with 8
  members and 500 context rows, fitted on a CPU, pickled to 935.6 MB before
  and 59.4 MB now. Loading it in a fresh process took a median of 2.77 s
  before and 3.59 s now, since the network is read from the checkpoint (5
  interleaved runs, 4 torch threads, 4-core Xeon at 2.8 GHz, torch 2.14.0,
  tabpfn 9.0.0).
- `predict_proba` normalizes each row's density once instead of twice, and
  `predict`, `score` and `evaluate` twice instead of three times, so that
  they still equal the metrics run on `predict_proba`'s output to the bit.
  Results move by float rounding only: densities by at most 1e-14 of a
  row's peak, point estimates and scores by at most 3.1e-15, with modes
  unchanged, on the test stand-ins and fakes of every backend. On 500 rows
  of 5,000 buckets, the median time of `predict_proba` fell from 0.047 s to
  0.034 s, its peak memory from 60 MiB to 41 MiB, and the median time of
  `predict` from 0.075 s to 0.048 s.
- The error for a non-numeric feature table names only the columns that
  fail to convert, not every column of an array.
- `lazy.datasets` reports each download at level INFO to the
  `lazy.datasets` logger instead of printing it, as scikit-learn's fetchers
  do; `logging.basicConfig(level=logging.INFO)` shows it. A cached copy of
  the wrong size now warns, with a `lazy.LazyWarning`, before it is fetched
  again.
- The warning for rows with probability outside the native grid, a plain
  `UserWarning` before, is the new `lazy.GridCoverageWarning`. Its text starts
  with "Densities are renormalised on the native grid" and gives the row count
  and the grid at the end. Every `UserWarning` class of lazy, and the warnings
  that were plain `UserWarning`s, now subclass `lazy.LazyWarning`, so
  `filterwarnings("ignore", category=UserWarning)` still catches them.
- `get_estimator`, `get_checkpoint`, `download_checkpoint`, `LazyModel`,
  `LazyEnsembleModel` and a backend's `fit` raise the new
  `lazy.UnknownNameError` for an unknown backend name or model version.
  They raised `KeyError` or `ValueError`, with messages of several formats.
- `fit` reports an unknown model version before a missing backend package.
  A missing package is still reported before any other bad parameter.
- `predict_cdf` returns each row's native CDF at the bin centers, exactly,
  as `predict_quantiles` and `predict_pit` do. It computed the CDF from the
  densities on the grid, which drops the probability outside the grid and
  adds a discretization error. On the test fakes and stand-ins, on 50 and
  500 bins over a range partly outside the support, values moved by up to
  0.32, mostly from the probability outside the grid; the median move was
  at most 0.006.
- `lazy.plotting.diagnostics.diagnostic_panel` computes the point estimates
  once instead of twice, with the same figure to the bit. On 5,000 rows and
  500 bins its median time fell from 0.59 s to 0.54 s.
- `import lazy` no longer imports h5py or scikit-learn's dataset loaders.
  `lazy.datasets` and `lazy.selection` load when first accessed, as
  attributes of `lazy` or by import, so code that uses them is unchanged.
- On its own buckets (the default grid of an unbagged TabPFN or LimiX model,
  and TabFM's `"grid"` bins with one dither), a histogram's densities are each
  bucket's mass over its width, computed directly instead of through
  differences of cumulative sums, which lost the relative precision of small
  bins. `predict_proba`, `predict` and `score` on that grid are 2.2 to 2.8
  times faster for a 5,000-bucket model (`benchmarks/cpu.py`), and their
  results move slightly toward the exact values: by up to 2.8e-11 of a row's
  peak on 1,000 rows of 5,000 uneven buckets, and more for very narrow buckets
  carrying little mass, which the old sums could round to zero.
- Normalizing densities builds fewer temporary arrays, so a 5,000-bucket
  model's `predict_proba`, `predict` and `score` are 1.7 to 2.0 times faster,
  and their peak memory falls from 88 MiB to 60 to 76 MiB
  (`benchmarks/cpu.py`), with the same results to the bit.
- A histogram's CDF builds fewer temporary arrays. On the CPU benchmark,
  `LazyEnsembleModel`'s peak memory falls from 119 to 99 MiB, and a bagged
  5,000-bucket model's `predict_quantiles` from 301 to 269 MiB, with the
  same results to the bit.
- `LazyEnsembleModel` pools its members one at a time, into one running sum,
  so it holds one member's distribution of a chunk instead of all of them.
  With two members on the CPU benchmark, its peak memory falls from 99 to
  96 MiB; the saving grows with the number of members. The results are the
  same to the bit.
- `predict_quantiles`, `predict_interval` and `predict_pit` reduce each of
  the model's `chunk_size` chunks of rows as it is predicted, instead of every
  row's distribution at once, so their peak memory no longer grows with the
  number of rows (TabFM, which predicts all its queries together, is
  unchanged): on 20,000 rows of a 5,000-bucket model it falls from 3.0 GiB to
  1.2 GiB with the default `chunk_size`, as measured. Their results are
  unchanged, but for float rounding: at most 1e-14 relatively, measured in
  one row of 120.
- A bagged model's quantiles and intervals, and the `mode` of its
  `predict_distribution`, build the histogram on its members' combined bucket
  edges for a block of rows at a time, instead of for every row at once, with
  identical results. With eight members of 5,000 buckets, the peak memory of
  `predict_quantiles` on 311 rows falls from 1,069 MiB to 295 MiB, and its
  time from 5.6 s to 1.8 s, as measured.
- `MixtureDistribution.to_histogram` and `to_qp` also build that histogram
  a block of rows at a time, with identical results. With eight components
  of 5,000 buckets on 1,000 rows, the peak memory of `to_histogram` falls
  from 1,298 MiB to 631 MiB, about twice its 305 MiB result, and its time
  rises from 1.11 s to 1.25 s, as measured.
- The minimum dependency versions are raised to ones that install and work
  together: scipy 1.13, scikit-learn 1.6, pandas 2.2.2, matplotlib 3.8.4 and
  h5py 3.11. The old floors allowed pandas and h5py builds for NumPy 1, with
  which `import lazy` crashed. CI now tests the floors.
- Every model is a scikit-learn regressor (`is_regressor` is now `True`), so
  `VotingRegressor`, `StackingRegressor` and `partial_dependence` accept it.
  Its tags now declare that it accepts NaN features, so selectors such as
  `SequentialFeatureSelector` pass NaN through, and that it requires a
  target. `score` is still the negative CDE loss.
- The logo sets "LAZY" as the row of a table: each letter in its own column,
  under a header row, between a top and a bottom rule. The letters and the
  square icon are unchanged.
- The `kumo` extra installs NVIDIA's `structured-data-models` 0.2.1 or
  later from PyPI, so Kumo Tabular no longer needs `lazy setup kumo`. The
  release's Kumo Tabular code is identical to the commit LAZY was validated
  on. Without a name, `lazy setup` does nothing for Kumo Tabular.
- On its native grid, TabICL and Kumo Tabular take each row's probability
  outside the grid from the CDF that tabulating the density already
  evaluates at the grid's ends, instead of interpolating every row's
  quantiles a second time. Densities, scores and the warning about that
  probability are unchanged to the bit.
- Densities of a histogram or a mixture of histograms on a grid other than
  their own buckets now come from differencing the distribution's CDF at the
  grid's edges, as quantile distributions' already did. They move by float
  rounding only. On the test fakes of every backend, the test stand-ins,
  the `LazyEnsembleModel` pools and the stand-ins of `benchmarks/cpu.py`,
  densities moved by at most 3.3e-13 of a row's peak (8.7e-12 absolute),
  and medians and scores by at most 5.2e-13 and 4.3e-13, both on the bagged
  benchmark stand-in. Densities on a model's own buckets, and those of
  TabICL and Kumo Tabular, are unchanged to the bit. The native grid of a
  bagged TabPFN or LimiX model, or of TabFM with more than one dither, joins
  the members' edges, so its densities move by rounding too. Where a bucket
  spans several bins of equal density, rounding can now pick another of
  those tied bins as the mode. With `benchmarks/cpu.py --repeats 5` (500
  query rows, a 4-CPU Linux machine, four threads, NumPy 2.5.3), the median
  time of `predict_proba` fell from 0.33 s to 0.27 s and its peak memory
  from 229 MiB to 172 MiB for four bagged members of 5,000 buckets, and from
  0.0132 s to 0.0117 s for 999 quantiles.
- `predict`, `score` and `evaluate` on a model that chunks its queries (every
  backend but TabFM, alone or through `LazyModel`) show one progress bar for
  the whole call; each member of a `LazyEnsembleModel` keeps its own. They
  used to show one bar per block of about 256 MB of densities, so several in a
  row for a large query set on a fine grid. Their results are unchanged.

### Deprecated

- `lazy.is_cached` returns `False` for an unknown backend or version and
  warns with a `FutureWarning`. From 0.7.0 it raises
  `lazy.UnknownNameError`.
- Features given as an array or list of strings that hold numbers (`str` or
  `bytes`) are still converted to float64, but warn with a `FutureWarning`.
  A DataFrame column of strings is still accepted without a warning, as in
  scikit-learn. From 0.7.0 they raise `ValueError`, as scikit-learn does.
- A DataFrame whose column names mix strings with other types is still read
  as having no feature names, but warns with a `FutureWarning`. From 0.7.0
  it raises `TypeError`, as scikit-learn does.
- Predicting on an `X` with no rows warns with a `FutureWarning` in
  `predict`, `predict_proba`, `predict_pdf`, `predict_cdf`,
  `predict_quantiles`, `predict_interval`, `predict_pit` and
  `predict_distribution`, which still return empty results. From 0.7.0 they
  raise `ValueError`, as scikit-learn does and as `fit`, `score` and
  `evaluate` already do.
- `lazy setup kumo` warns with a `FutureWarning` and will be removed in
  0.7.0. It still installs `structured-data-models` when
  `sdm.models.KumoTabular` does not import. The `requested` argument of the
  backends' `setup` hook, which only this path uses, goes with it.
  `lazy.models.kumo.REPOSITORY_BUILD`, the git requirement it used to
  install, also warns and will be removed in 0.7.0.
- `Grid.rebin` and `Grid.from_quantiles` warn with a `FutureWarning` and
  will be removed in 0.7.0, since nothing in LAZY uses them now.
  `HistogramDistribution(edges, probs).on_grid(grid)` and
  `QuantileDistribution(levels, values).on_grid(grid)` replace them, but
  they normalize the densities by the grid's convention, and the second adds
  tails beyond the outermost levels.
- The `bin_edges` argument of the `lazy.metrics` functions warns with a
  `FutureWarning` and will be removed in 0.7.0. Results are unchanged. Pass
  `lazy.Grid.from_edges(bin_edges, normalization="histogram")` as the grid
  instead.
- `lazy.plotting.style.better_step`, `stacked_hist`, `running_median`,
  `side_colorbar` and `grid_figsize` (also `lazy.plotting.grid_figsize`) warn
  with a `FutureWarning` and will be removed in 0.7.0. Nothing in lazy uses
  them, and they still work.

### Removed

- `lazy.datasets` no longer reads files cached in `~/.cache/lazy-photoz`,
  the directory used before the package's rename in 0.1.0, which has warned
  since then. Files left there are downloaded again into `data_home()`.
- The backend class attribute `setup_needs_name`, and the `then` argument
  of `lazy.models._ensemble.import_extra`, are removed, since no backend
  needs them now. `lazy setup --help` no longer lists backends that
  install only when named.
- The `backends` dependency group. A source checkout gets every backend
  with `uv sync --extra all`.

### Fixed

- LimiX-2 fits a bagged context in which one bag's targets are all equal.
  It raised `ValueError` when such a bag's standard deviation rounded to
  about 1e-17 rather than to 0; the bag is now left unscaled, as TabICL and
  Kumo Tabular leave it.
- With `tabpfn` 9.2 or later installed, TabPFN passes
  `enable_torch_compile=False` instead of leaving it to upstream's default,
  so a later default cannot change its densities. Outputs do not change.
- The docs state each measured figure with its setup, and the figures that
  their sources or re-measurements contradict are corrected. TabFM's
  key/value cache saves a ratio of 1.6 in time at the defaults (30.1 s
  against 47.4 s), not 26 times the compute, and `TabFMPerformanceWarning`
  now says so. LimiX-2's cache takes about 3 GB per member at 20,000 rows,
  not 2 GB. A refit on a shared
  network takes 0.03 s for TabPFN-3.5 and 0.1 s for LimiX-2, from 0.7 s and
  1.3 s. TabFM in bfloat16 moves a typical row's density by about 2% of its
  peak and single bins by up to 15%, and the NLL on DC1 by at most 0.002;
  TabPFN's int8 cache moves a row by up to 3% of its peak. Smaller
  corrections: the rms error of extrapolation on the chirp reaches 2.5, Kumo
  Tabular matches NVIDIA's code to 2e-7 and its cached GPU path to 0.6% of a
  row's quantile spread, and TabFM's `n_dither=3` costs 1.8 to 2.8 times a
  prediction.
- `load_dataset("bike_sharing")` and `load_dataset("kings_county")` load
  under pandas 3.1, where they raised a `TypeError` from scikit-learn's pandas
  ARFF parser. These two datasets are now read with scikit-learn's
  `liac-arff` parser. Their categories are unchanged. Their floats can differ
  by one unit in the last place from what the pandas parser gave under
  pandas 3.0, and `kings_county`'s integer columns are now float64.
- `on_grid`, and so `predict_proba`, keeps the mass of a zero-width bucket of
  a histogram, which `cdf`, `ppf` and `mean` already counted as a point mass.
  It dropped that mass before: masses `[0.5, 0.5]` in buckets with edges
  `[0, 1, 1]` gave bin masses `[0.5, 0.5, 0, 0]` on the edges
  `[0, 0.5, 1, 1.5, 2]`; they are now `[0.25, 0.25, 0.5, 0]`. Such buckets
  arise from TabPFN's float32 borders, which `bucket_masses` returns without
  the regressor.
- A point mass on a bin edge, from a zero-width bucket or from tied
  quantiles, now falls in the bin above the edge, and one on the grid's top
  edge in the last bin, as `Grid.bin_index` assigns a true value there for
  the scores. `histogramize` counted it in the bin below, and dropped one on
  the grid's bottom edge, as did the probability outside the grid that the
  native-grid warning counts. Distributions without point masses are
  unchanged to the bit. `Grid.rebin` now computes its densities as
  `HistogramDistribution` does, so it gets this fix too.
- A TabPFN model fitted on a GPU can now be unpickled on a machine without
  one. Its pickle held the regressors' CUDA tensors, which torch refuses to
  load there.
- A LimiX or TabFM model fitted on a GPU with `device="auto"` and unpickled
  on a machine without one now runs on the CPU with mixed precision off, and
  its `provenance_` says so. LimiX already moved to the CPU but kept mixed
  precision on in `mixed_precision_` and `provenance_`, and TabFM tried to
  load its weights on the missing GPU. In the other direction, a TabFM or
  TabPFN model fitted on the CPU with `device="auto"` and unpickled on a
  machine with a GPU now runs on that GPU, as TabICL and Kumo Tabular
  already did.
- An unpickled `LazyEnsembleModel` now reports its members' devices as they
  are after unpickling in `provenance_["members"]`, not as they were when
  pickled.
- An unpickled TabICL model predicting from two threads at once could load
  a second copy of its network from the checkpoint and then raise an
  `AttributeError`. The network is now attached once, under a lock.
- An unpickled Kumo, LimiX or TabICL model predicting from two threads at
  once could read the checkpoint path of the machine that made the pickle,
  which on another machine does not exist. The path is now found again
  before the model marks it found.
- LimiX-2 predicting from two threads at once could leave `sys.stdout` on
  a discarded buffer, so that later prints vanished. The threads now take
  turns to silence upstream's prints.
- An unpickled Kumo model predicting from two threads at once recorded each
  key/value cache twice, one recording after the other, and briefly held
  two caches on the device. It now records each cache once, under a lock.
- An unpickled LimiX model predicting from two threads at once could fail
  with a `TypeError`, or leave members uncached depending on timing: the
  second thread used the key/value caches before the first had rebuilt
  them. The second thread now waits for the rebuild.
- Threads predicting on one TabFM model changed its `bin_prior_`, which
  every prediction wrote. `fit` now sets it. Its value is the same: the bin
  fractions of the last member group's context, at the last dither. A model
  pickled without it gets it when unpickled.
- The warning that a cached checkpoint snapshot may be incomplete names the
  user's line, as lazy's other warnings do, instead of a line inside lazy.
- TabPFN no longer claims that chunking the queries gives the same bits on a
  CPU (`exact_chunking` is now `False`), and Kumo Tabular's docs no longer
  claim a bit-for-bit cache there: on a 4-core x86 CPU both agree only to
  float rounding. Kumo Tabular's `kv_cache_rtol` is 1e-3, above the largest
  difference measured there, 2.2e-4 of a density.
- LimiX-2's `provenance_["kv_cache"]` is `False` when no member's cache fit
  in the device's memory, as `kv_cache_` already was. It said `True`. The
  warning about uncached members now also says that a smaller `bag_size` or
  fewer `n_estimators` needs less memory and runs faster, but changes the
  answers.
- A row slice or a concatenation of a `MixtureDistribution` keeps its
  weights bit for bit, instead of normalizing them again. For a bagged model
  of 6, 7, 13 or some other numbers of members, a second normalization moved
  them by one unit in the last place, so `predict_distribution(X).ppf` and
  a slice of it differed from `predict_quantiles` in the last bits. They now
  agree exactly, and `predict_distribution` returns weights that differ from
  before by at most one unit in the last place.
- `MixtureDistribution` and `QuantileDistribution.average` raise a
  `ValueError` for weights that are not finite, are negative, or do not have
  a positive finite sum. All-zero or infinite weights used to give NaN
  weights, and so NaN results, with only a `RuntimeWarning`.
- A `Grid` copies the edges it is given, instead of making the caller's
  array read-only.
- Two grids compare equal when their edges agree to 1e-12 of the largest
  edge's magnitude and to 1e-6 of the narrowest bin's width, instead of to
  1e-12 absolutely. A grid rebuilt from its
  own centers far from zero (from 10⁷) was unequal to itself, and grids whose
  edges are all below 1e-12 were equal however they differed. The metrics
  check a `bin_edges` passed with a `Grid` by the same rule, and score with
  the grid's own edges.
- An empty row of a `HistogramDistribution` (all masses zero) put
  probability on its zero-width buckets, which made a point mass at each.
  It is now uniform over the buckets of positive width only.
- On Windows, two processes downloading the same dataset file into a
  shared cache no longer fail with a `PermissionError`: the one that finishes
  second keeps the copy already in place.
- The API reference describes every public constant. Most showed as empty
  entries, since the descriptions were comments that it does not read.
- A target with several columns raises a `ValueError`; one with half as
  many rows as X was flattened and fitted on interleaved values. A column
  vector is flattened with a `DataConversionWarning`, as in scikit-learn,
  which points at the caller's line.
- Sparse features raise a `TypeError` that names the dense alternative, and
  complex features or targets raise instead of losing their imaginary
  part. The errors for `y=None` and for a wrong or zero feature count use
  scikit-learn's wording.
- TabFM's `n_dither` and `keep_cache_on_device`, and TabPFN's
  `ignore_pretraining_limits`, are validated at `fit` with a `ValueError`
  that names the argument. A float or string `n_dither` failed deep inside,
  and `n_dither=True` was taken as 1.
- `LazyModel.set_params(model=...)` with a value that is not a backend name,
  such as an array, no longer raises; as for any unknown name, `fit` refuses
  it. scikit-learn's `check_do_not_raise_errors_in_init_or_set_params` now
  passes.
- A pandas Series target works on pandas 2.x: `fit`, `score`, `evaluate`
  and `predict_pit` raised `TypeError` for it, since NumPy's masked-array
  helper read the Series' internal block manager instead of its values.
- A TabFM build that has `TabFM.prefill` and `TabFM.decode` but lacks
  another API that lazy's KV-cache path calls, such as
  `EnsembleGenerator.transform_context_only`, now falls back to upstream
  `predict_proba` with a `TabFMPerformanceWarning`. Prediction raised
  `AttributeError` before. `lazy setup` now installs the pinned repository
  build over such a build.
- The documentation no longer calls TabPFN-3.5-fast a smaller copy of
  TabPFN-3.5, which it is not, and no longer gives a CDE loss for it that
  disagrees with the scaling page's table. Several facts that pages
  repeated, such as TabPFN's pretraining limits on the limits page, now
  link to the page that holds them, and the pages no longer describe plans,
  past behaviour or the test suite. The citation's BibTeX entry has a plain
  key and keeps the title's capitals.

### Security

- LimiX's source, which `lazy` downloads into its cache, is checked against
  a pinned hash of the validated commit's code before it runs, and runs
  from a private copy. Before, code or bytecode planted in a shared
  `LAZY_DATA_HOME` ran in every LimiX user's `fit`. A checkout named by
  `LAZY_LIMIX_SRC` is still run as it is.
- `fetch_dc1` checks the cached DC1 test file's SHA-256 before it unpickles
  it, once per process. Its catalog has an object column, so loading it
  unpickles, and so runs, what the file holds. Before, any cached file of
  the right size was trusted, so anyone able to write to a shared
  `LAZY_DATA_HOME` could plant code there.
- The other DC1 arrays load without pickle.

## [0.5.1] - 2026-10-28

A citation release, which archives lazy-tfm on Zenodo with its new
citation metadata.

### Added

- lazy-tfm is citable: every release is archived on Zenodo, under the
  concept DOI 10.5281/zenodo.23751881, and `CITATION.cff` gives both authors
  with their ORCIDs and the ML4PS 2026 paper as the preferred citation, which
  GitHub shows as "Cite this repository". The "Citing" page gives Zenodo's
  BibTeX entry, and the README carries the DOI badge.

## [0.5.0] - 2026-10-28

A documentation release: a tutorial on feature importance, a guide page on
Apple silicon and AMD GPUs, and a README that points to the documentation.

### Added

- The tutorials gain "Feature importance", which uses scikit-learn's
  permutation importance and SHAP values to show which features drive a
  model's prediction and its uncertainty.
- The User guide gains "Apple silicon and AMD GPUs", on what to expect of
  each model on hardware other than NVIDIA GPUs, which LAZY has not been
  tested on, and what to try there.

### Changed

- The README keeps only its opening and points to the documentation, which
  holds everything it used to repeat.
- "Adding a backend" and its worked example sit under "Contributing to
  lazy-tfm" in the documentation's sidebar.

## [0.4.0] - 2026-10-17

### Added

- NVIDIA's Kumo Tabular joins as a backend: `LazyModel("kumo")`, or
  `lazy.KumoQuantile`, in three sizes (`version="v1-large"`, the default,
  `"v1-medium"` and `"v1-small"`), with its weights under the OpenMDW License
  1.1, which permits commercial use. `pip install 'lazy-tfm[kumo]'` installs
  its dependencies and `lazy setup kumo` installs NVIDIA's
  `structured-data-models` from GitHub, since it is not on PyPI. Its own recipe, its trimmed mean of
  the members' quantiles included, is pinned as `transforms="auto"`.
- The documentation gains "Adding a backend", a contributor's page with the
  contract a new backend meets, a skeleton module and a checklist, and
  "Worked example: Kumo Tabular", which follows the Kumo backend through it.
- Backends gain class hooks for what shared code used to do by name:
  `cpu_note`, `prefetch`, `clear_upstream_caches` and `setup`, which
  `lazy setup` now runs for every registered backend, or for the backends it
  names (`lazy setup kumo`).
- Each pinned checkpoint describes its model (`display_name`, `parameters`,
  `size_bytes`, `license_name`, `gpu`, `cpu`), and each backend its method
  (`method_note`). The documentation's tables of the models are written from
  them at every build.
- `QuantileDistribution.trimmed_average` combines quantile functions by a
  trimmed mean, and a backend can combine its members that way
  (`member_combination="quantile_trimmed_average"`, with
  `member_trim_fraction` and a `_predict_members` hook), with the trim taken
  over every member of the ensemble at once.
- Backends gain two class attributes: `context_limit_note`, which says in the
  `ContextSizeWarning` what is known of a model's context limit (LimiX-2
  degrades beyond it, while Kumo Tabular was only pretrained up to it), and
  `setup_needs_name`, from which `lazy setup --help` lists the backends it
  installs only when they are named.
- A `backends` dependency group gives a checkout of the repository Kumo
  Tabular's `structured-data-models` at the validated commit
  (`uv sync --extra all --group backends`). It is not a default group, since
  it brings PyTorch, so a plain `uv sync` and CI stay light, and in a checkout
  `lazy setup` prints that command instead of a `uv add`.

### Changed

- The probability beyond the outermost quantile of a `QuantileDistribution`
  (TabICL, Kumo Tabular) is spread evenly over one quantile spacing past it,
  rather than sitting as a point mass on it, which made a one-bin spike on a
  fine grid that could become the mode and raise the CDE loss. Tied
  outermost quantiles use the nearest spacing that is not zero, and only a
  constant row keeps its point mass. Densities between the outermost
  quantiles are unchanged, `ppf` below the first level or above the last now
  falls inside the tails, `to_qp` passes the tails' ends to qp, and the
  TabICL and Kumo Tabular golden densities were recorded again.
- Kumo Tabular combines its members by a plain mean under an explicit
  `transforms`, which drops every model's recipe extras, and by the creators'
  20% trimmed mean only under `transforms="auto"`; `trim_fraction_` and
  `provenance_` record the trim used. Its random sign flips of the columns and
  the target stay under any `transforms`.
- TabICL and Kumo Tabular set `n_quantiles_` at `fit`, and a prediction no
  longer changes any attribute of the estimator.
- Kumo Tabular's `provenance_` records each group's transforms and column
  shuffle, and an unpickled model's records follow the device it now runs on.

- The `EnsembleSizeWarning` message no longer quotes measured losses; it
  points to "Ensembles of models" in the documentation, which gives them.
- `lazy-tfm` now requires NumPy 2.0, which the metrics already needed.
- A fit that fails, or whose inputs are refused, leaves the model unfitted
  rather than keeping a half-updated earlier fit.
- TabICL and Kumo Tabular no longer claim bit-for-bit chunking: a one-row
  chunk differs from a longer one by float rounding (about 1e-6 on a CPU).
- `datasets.load_trainz` returns both files on the DC1 grid, as densities.
- `SelectionSplit` keeps its parent catalog, so that `summary` can describe it
  in any band and depth.

### Fixed

- Distributions: a CDF rounding just above 1 made `histogramize`, the
  mixtures' quantiles and mode, and the ensemble's pooling raise, and PIT
  could exceed 1; a value on a histogram's last edge counted as outside it
  (density and NLL); concatenating mixtures with different weights gave
  wrong answers; variances lost their precision far from zero.
- Threads: fits and predictions sharing a TabICL network could answer from
  each other's context, and overlapping threaded fits could deadlock on the
  network cache or leave TabPFN's loader replaced.
- TabICL pickles no longer carry the network or a fixed checkpoint path, so
  they load on another machine and a bagged model shares one network.
- Masked astropy columns and arrays are read with their masked entries as
  missing, instead of their raw values (a -99 placeholder became a target).
- The soft outlier clip no longer turns a column with one observed context
  value into missing values.
- LimiX drops a column that is constant on the context apart from missing
  values, which made a query's answer depend on the rest of its chunk.
- Bagged TabFM keeps the probability of a coarse bin that no bag reaches.
- A constant context target on TabICL or Kumo Tabular is scaled by one, found
  by its exact range. Before, the rounding of its standard deviation decided
  between a nearly point-like answer (a target of 0.1) and one of full width
  (a target of 0.3).
- The warning of TabICL and Kumo Tabular about probability outside the native
  grid counts the exact probability there, tails included.
- Kumo Tabular refuses `device="mps"`, which has no double precision, with a
  clear error before it loads the weights.
- `lazy setup` decides whether it runs in a uv project from the environment it
  runs in, not from the working directory, so it installs into a pip or conda
  environment used from inside a uv project's directory. In a uv project's
  own environment it prints the `uv add` to run (with `--project` when run
  from elsewhere) and says why it exits with an error, under `--dry-run` too.
- A partly downloaded snapshot checkpoint (TabFM's) no longer counts as
  cached.
- TabPFN's `bucket_masses` returns the float64 bucket borders the backend
  uses, given the regressor.
- Datasets: downloaded files are readable by other users of a shared data
  directory; `holdout_rows` are validated and a biased training set is never
  empty; the PIT plots and `binned_quantiles` drop non-finite and
  out-of-range values; `SelectionSplit.summary` uses the band and depth it is
  given for the catalog row.

## [0.3.0] - 2026-10-08

A cross-model ensemble, `LazyEnsembleModel`, pools the densities of several
models fitted on the same context.

### Added

- `lazy.LazyEnsembleModel` fits several models on the same context and pools
  their densities with equal weights: `pooling="geometric"` (the default, a
  renormalized product), `"linear"` (a mixture) or `"quantile"` (averaged
  quantile functions), on a fine internal grid (`native_grid_`, `pool_bins`).
  Members are backend names or configured models, tunable as
  `<member>__<parameter>`; `lazy.EnsembleSizeWarning` is raised when two or
  more members are fitted on fewer than 3,000 context rows. The User guide
  gains "Ensembles of models", and the tutorials an ensemble example.

### Changed

- The figures of "What are Tabular Foundation Models?" are drawn as SVG, and
  the page's overview is revised.

## [0.2.0] - 2026-10-05

Every backend now takes one set of parameters with one set of defaults, and no
upstream default decides a prediction unseen. **Default predictions change**
(below); to reproduce 0.1.x numbers, pin `random_state` (TabPFN and TabICL 42,
TabFM 1) and, on TabFM, `n_estimators=4`.

### Added

- `lazy setup` (also `python -m lazy setup`) finishes the installs PyPI
  cannot: it installs TabFM's repository build, with its KV-cache API, over
  the PyPI release, with pip or uv, and downloads LimiX's source. In a uv
  project it prints the `uv add` that keeps the build instead of installing
  one `uv sync` would undo. `--dry-run` says what it would do.
- LimiX's source no longer needs installing: when neither `LAZY_LIMIX_SRC`
  nor an installed `LimiX` provides it, the archive of the validated commit is
  downloaded once into `limix/<commit>` under the catalogs' cache directory
  and loaded from there. `download_checkpoint("limix")` fetches it too,
  `is_cached("limix")` checks for it, and `HF_HUB_OFFLINE=1` prevents the
  download.
- TabFM's opt-in `n_coarse_bins="grid"`, `n_fine_bins="grid"` takes its
  classes from the constructor's `y_grid` (at most 100 bins), so the density
  lives on that grid with no rebinning; empty bins get zero probability.
  `provenance_["bins"]` records the layout, and new fitted attributes `bins_`,
  `n_coarse_bins_`, `n_fine_bins_` and `bin_grid_` expose it.
- Loaded networks are shared across fits in one process: a later fit with the
  same backend, version, checkpoint (file and pinned revision), device and
  weight precision reuses the network instead of reading the checkpoint again,
  so a grid search or a sweep loads each network once (a one-member refit on
  500 rows on a GB10: TabPFN-3.5 0.8 s to under 0.1 s, LimiX-2 1.5 s to
  0.2 s). Predictions are bit-identical with and without sharing.
  `lazy.clear_model_cache()` frees the networks, and
  `lazy.set_model_cache(False)` or `LAZY_MODEL_CACHE=0` turns sharing off.
  TabFM's backbone goes through this cache instead of TabFM's own, which could
  not be emptied.
- `Distribution.pit(values)` gives each row's CDF at its own value, shape
  `(n_rows,)`, exactly and without the `(n, n)` table `cdf` would build, and
  `predict_pit(X, y)` gives exact PIT values from the native distribution.
- A logo: "LAZY" with the L, A and Y drawn as data and the Z as predictions
  with error bars, in the docs, the README and the favicon. It is drawn by
  `docs/logo/make_logo.py`.
- `softmax_temperature`, `mixed_precision` and `outlier_threshold` on every
  backend. `softmax_temperature="auto"` is the checkpoint's calibrated value
  (TabICL, with no softmax, takes only `"auto"`); `mixed_precision=True` uses
  each model's reduced-precision path on a GPU and float32 everywhere else;
  `outlier_threshold` is the soft clip TabPFN, TabICL and TabFM share, applied
  by `lazy` on LimiX-2, with `"auto"` meaning the model's own clip under
  `transforms="auto"` and none under an explicit recipe. `provenance_` records
  the values used.
- The registry enforces every shared parameter's default, not only some.
- TabPFN-3.5-fast (`LazyModel("tabpfn", version="v3.5-fast")`) is treated as
  CPU-friendly: it fits on a CPU without the slow-CPU warning, which now
  suggests it beside TabICL. A backend can declare such versions with
  `cpu_friendly_versions`.
- `predict_interval(X, coverage=0.95)` on every model: the central interval
  holding `coverage` of each row's probability, shape `(n_samples, 2)`,
  computed exactly from the native distribution.
- `lazy.datasets.load_dataset(name)` and `list_datasets()`: one loader for
  the demonstration datasets (California housing, insurance, diamonds, King
  County, bike sharing, wine quality, Ames, concrete, energy, kin8nm,
  protein, yacht, Year Prediction MSD, all pinned to an OpenML data id, and
  DC1), downloaded once and cached under `data_home()`, and `"chirp"`, a
  one-feature toy problem generated on the spot (a noisy chirp with chunks cut
  out as the test set, its size, noise and gaps set by keywords).
  `split=True` returns the train/test split of DC1 (the challenge's) and of
  the chirp (its gaps), as two `Dataset`s or, with `return_X_y=True`, as
  `X_train, X_test, y_train, y_test`.
- Three proper scores in `lazy.metrics`: `crps` (the continuous ranked
  probability score), `nll` (the negative log predictive density, floored at
  `NLL_DENSITY_FLOOR`) and `pinball_loss` (for `predict_quantiles`), with
  per-object `per_object_crps` and `per_object_nll`. `summarize`, `evaluate`
  and `PDFMetrics` gain `crps` and `nll`, appended after the existing columns,
  which are unchanged.
- New documentation pages: the landing page's demo, "What are Tabular
  Foundation Models?", and a page for each supported model under "Supported
  models". The quickstart is gone; its advice for machines without a GPU is
  now in the installation page. The figures are drawn by
  `docs/figures/make_figures.py`.
- The User guide is rebuilt as explanation and reference: what tabular
  foundation models are, from model output to distribution (with the
  metrics), one interface for every model, choosing a model, scaling and
  performance, limits and pitfalls, reproducibility, clusters and offline
  use, the demo datasets, and an FAQ. Its worked examples move to the
  tutorials.
- The Tutorials page is a thumbnail gallery, generated by `docs/conf.py`
  from each tutorial's title, optional `gallery: description:` metadata and
  the figure cell tagged `thumbnail`, which `execute.sh` cuts into
  `thumbnails/<name>.png` on the `tutorials` branch.

### Changed

- TabFM's `n_coarse_bins` and `n_fine_bins` default to `"auto"`:
  floor(sqrt(n/5)) bins per level (2 to 10), about five context rows per bin.
  Contexts of 500 rows or more keep 10x10 and give bit-identical predictions;
  on yacht's 277 rows CRPS goes from 0.631 to 0.517 and NLL from 1.28 to 0.50.
  TabFM now fits contexts of any size under `"auto"`, and `n_dither=3` is
  documented as the setting to use when accuracy matters.
- `load_dataset("diamonds")` returns cut, color and clarity as ordered
  categoricals from worst to best (cut Fair to Ideal, color J to D, clarity I1
  to IF), so `.cat.codes` gives their natural order; it raises `ValueError` if
  the source's categories change.
- Bagging is the same on every backend. `lazy` draws every member's bag (the
  paper's draw), and each member fits its transform, outlier clip and target
  standardization on its own bag. TabPFN runs one regressor per bag, sharing
  one loaded network, instead of its own row subsampling, which standardized
  the target and placed its buckets on the whole context. TabFM's members are
  handed `lazy`'s bags (coarse level: the bag; fine level `j`: the bag's rows
  in coarse bin `j`) instead of drawing their own through `max_num_rows`, with
  their preprocessing refitted per member; bagged TabFM members run one at a
  time. Under bagging the native grid of TabPFN and LimiX-2 is the union of
  every member's buckets, and TabICL's spans every context target.
- Member seeds come from `SeedSequence([random_state, i])`, and a group is
  seeded by its first member, replacing `random_state + i` and
  `random_state + 1000 * g`, which gave neighboring seeds overlapping members.
  **Default predictions change** by about the scatter between seeds; the
  golden files are re-recorded.
- The point metrics and plots measure plain residuals, `y_pred - y_true`, by
  default: `scale` defaults to `"none"` in `evaluate`, `summarize`,
  `summarize_scores`, `point_metrics`, `evaluate_grid_pdfs`, `plot_residuals`
  and `diagnostic_panel` (new there). Pass `scale="1+y"` for the
  photometric-redshift convention and DC1's numbers. Likewise
  `plot_actual_vs_predicted` draws DC1's outlier boundary only with
  `outlier_lines=True`.
- A model without a native grid defaults to 200 bins over its training
  targets' range, widened by 5% on each side, instead of DC1's grid;
  `as_grid(None)` raises, since only a model knows its default. `fit`
  records the targets' range as `y_range_`.
- `lazy-tfm[all]` installs everything, the `qp` extra included; a test keeps
  every future extra in it.
- One default per parameter on every backend: `n_estimators=8` (TabFM had 4),
  `random_state=0` (TabPFN and TabICL had 42, TabFM 1), `chunk_size=8192`
  (TabPFN, TabICL and TabFM had 16,384).
- `transforms="auto"` is each model's recipe written out in `lazy` for every
  version, so an upgrade of tabpfn, tabicl or tabfm cannot change it; with
  numeric features TabPFN, TabFM (in bfloat16) and LimiX-2 (8 or 16 members)
  predict exactly as before.
- An explicit `transforms` value is all the model sees: TabPFN's fingerprint
  feature, polynomial features, SVD components and target transforms, and
  TabICL's and TabFM's 4-sigma clip, are off unless asked for. A transform
  name runs on a model's own implementation only where that is the shared
  definition; elsewhere `lazy` applies it. Explicit recipes such as `"limix"`
  therefore predict differently than in 0.1.x.
- Every column is numeric on every model: TabPFN no longer takes a column with
  fewer than four distinct values for a category.
- TabICL uses mixed precision on a GPU at every context size (upstream only
  from 1,024 context rows or 60 features), keeps its features in float64
  through its preprocessing, and averages its members in a fixed order, so a
  seed gives the same answer in every process.
- TabFM runs in float32 on a CPU (bfloat16 before) and in bfloat16 on a GPU.
- LimiX-2 shuffles a bagged member's columns as upstream does, after its
  pipeline, rather than permuting the inputs.

### Renamed

The general-purpose API no longer uses redshift vocabulary; it follows
scikit-learn's `y` for the target. Only `lazy.datasets` and `lazy.selection`,
which load astronomical data, keep it. There are no aliases: replace

| 0.1 | 0.2 |
| --- | --- |
| `z_grid` (every estimator, `LazyModel`, `predict_proba`, `predict`, `score`, `evaluate`, metrics, plots) | `y_grid` |
| `z_true`, `z_pred` (metrics, plots) | `y_true`, `y_pred` |
| `Grid.z_min`, `Grid.z_max`, `Grid.linear(z_min, z_max, n_bins)` | `Grid.y_min`, `Grid.y_max`, `Grid.linear(y_min, y_max, n_bins)` |
| point estimates `"z_peak"`, `"z_weight"`, `"z_mean"`, `"z_median"` (`predict(method=)`, `POINT_ESTIMATORS`, `grid_point_estimates` keys, `point=`) | `"mode"`, `"peak_mean"`, `"mean"`, `"median"` |
| `metrics.z_peak`, `metrics.z_weight` | `metrics.mode`, `metrics.peak_mean` |
| `plotting.plot_zphot_ztrue` | `plotting.plot_actual_vs_predicted` |
| `plotting.plot_nz` | `plotting.plot_stacked_pdfs` |
| `scale="1+z"` | `scale="1+y"` |
| summary column `median_abs_ez` | `median_abs_error` |
| `lazy.DC1_GRID`, `lazy.grid.DC1_GRID` | `lazy.datasets.DC1_GRID` |

### Removed

- TabPFN's `n_estimators="auto"`.
- TabFM's `decode_chunk_rows`: `chunk_size` bounds both of its paths, and `0`
  means one pass on both.
- TabFM's `provenance_["bag_rows_drawn_by"]` and `_members.GROUP_SEED_STRIDE`.

### Fixed

- TabFM's bfloat16 rounding on a GPU is documented at its measured size, about
  3% of a typical row's peak density and up to a quarter of the peak in single
  bins on any path, with CRPS and NLL moving about as much as with a change of
  seed; the docs had claimed a few percent between the cached and uncached
  paths.
- Chunked TabPFN predictions on a CPU are bit-identical to unchunked ones
  again: histogram-grid normalization sums each row on its own rather than in
  one BLAS matrix-vector product, whose rounding depended on how many rows came
  with it.
- `Distribution.on_grid(grid)` returns exactly what `predict_proba(X, grid)`
  returns for histogram and mixture distributions too. It dropped probability
  outside the grid without renormalizing and ignored the grid's normalization,
  so on `DC1_GRID` it was off by up to about 18% for low-redshift objects.
  `predict_proba` is unchanged.
- The docs say what `fit` costs: it trains no weights, but with `kv_cache=True`
  it runs the context through the network once per member (TabFM defers that
  to `predict`). Limits and pitfalls gains a section on output grids finer than
  a model's own bins, which can show spurious peaks.
- With LimiX's code from `LAZY_LIMIX_SRC`, `provenance_["package"]` reads
  "LimiX (source checkout at <commit>)" instead of "LimiX (not installed)".
- The `plot_pit_qq` and `plot_pit` docstrings describe the PIT shapes
  correctly: an S-shape means densities too narrow or too wide, and a curve
  wholly below or above the diagonal (a sloped histogram) means predictions
  biased high or low.
- TabPFN checks its size limits on each member's bag, so a `bag_size` within
  the limit runs a larger context (above the CPU cap included) without
  `ignore_pretraining_limits`, and the error names the `bag_size` and
  `n_estimators` that fix it. Bagged TabPFN no longer loads one network per
  member (peak memory 8.05 GB against 4.34 GB unbagged on a 43,730-row
  context; 1.90 GB now).
- LimiX-2's `ContextSizeWarning` is documented as firing for bags larger than
  20,000 rows too.
- `n_estimators` is exactly the number of members on every model: TabICL ran
  fewer when its column orders ran out (six of eight with three features), and
  LimiX-2 with four members or fewer ran only its quantile pipeline.
- TabFM's `bag_size` could give a member one row too many, and its provenance
  listed bag rows that TabFM, which draws its own, never used.
- `feature_shuffle=False` held on TabFM only up to 500 features.
- The docs' exactness claims for chunking and the cache now hold: exact on a
  CPU, to the rounding of the precision under mixed precision on a GPU.

## [0.1.1] - 2026-09-29

### Fixed

- The README, quickstart and docs landing page passed the grid to `evaluate`
  positionally, where it is read as `method`, and failed; they now pass
  `z_grid=`. They also scored the first 20,000 DC1 test rows, which the file
  sorts by redshift (median 0.29 against 0.64), and now take a random 20,000.

## [0.1.0] - 2026-09-29

The first release. Everything below is new.

### Added

- Photometric-redshift densities from pretrained tabular foundation models,
  behind the scikit-learn estimator API: `fit`, `predict_proba` (densities on a
  redshift grid), `predict` (point estimates), `score` (negative CDE loss) and
  `evaluate` (the full metric table).
- Three backends, each an optional extra: `tabfm` (TabFM v1.0, a hierarchy of
  in-context classifiers), `tabicl` (TabICLv2, quantile regression) and
  `tabpfn` (TabPFN v2 to v3.5, the bar distribution). `LazyModel(name, ...)`
  selects one by name.
- Pinned checkpoint revisions for every backend version, `provenance_` on every
  fitted model, and `download_checkpoint` / `is_cached` for offline use.
- `Grid`: output binning, normalisation and exact, mass-conserving
  rebinning. The grid is chosen at prediction time, so one fitted model answers
  on any grid.
- `lazy.metrics`: the LSST DESC PZ Data Challenge point and PDF metrics, and
  `summarize`.
- `lazy.datasets`: the DC1 catalogue (download, checksum, cache), feature views
  through `Catalog.features`, and `fetch_dc1_biased`, a spectroscopically
  selected training split.
- `lazy.selection`: the HSC spectroscopic selection function, ported from RAIL.
- `lazy.plotting`: diagnostic figures and a publication style.
- Progress bars while predicting (`progress="auto"`), and exact chunking of
  query rows to bound memory (`chunk_size`).
- A `TabFMPerformanceWarning` when TabFM falls back to its uncached path.
- Support for Python 3.12, 3.13 and 3.14.
- `Grid(normalization="histogram")`: densities constant across each
  bin, normalised as `sum(p * widths) == 1`; the metrics (`cde_loss`,
  `summarize`, `grid_point_estimates`, ...) take `bin_edges=` to score such
  grids exactly, and estimators use it automatically. Existing grids keep the
  trapezoid (DC1) convention, byte for byte.
- A uniform feature layer for every foundation-model backend
  (`lazy.models.ContextEnsembleEstimator`): the same parameters mean the same
  thing on every model -- `kv_cache`, `n_estimators`, `feature_shuffle`,
  `transforms` (a shared vocabulary: `none`, `power`, `quantile`,
  `quantile_uniform`, `quantile_rtdl`, `robust`, each optionally
  `+original`, plus recipes such as `"limix"`; `"auto"` keeps each model's
  own), and `bag_size` (per-member row subsets) -- translated to each model's
  own machinery where it has it and scaffolded where it does not. The default
  output grid is the model's native grid. `ContextSizeWarning` when a context
  exceeds what a model handles without bagging.
- `lazy.models.registry.register(name, cls)`: backends join the registry only
  through it, and it refuses a class that lacks the uniform features. A
  two-tier conformance suite runs every registered backend: parameter and
  planning checks always, and behavioural checks (cache, chunking, bagging,
  transforms, quantiles, native grid) with the checkpoints.
- `predict_distribution(X)` (the model's native distributions) and
  `predict_quantiles(X, quantiles)` (exact, from the native distribution) on
  every estimator; `z_grid="native"` asks a model for its own grid.
- `lazy.distributions`: per-galaxy redshift distributions in each model's
  native form (`HistogramDistribution`, `QuantileDistribution`,
  `MixtureDistribution`) with exact `pdf`, `cdf`, `ppf`, `sf`, `rvs`, `mean`,
  `median`, `mode`, `std`, `var`, `interval` and `histogramize`, following
  scipy.stats and LSST DESC's qp; `to_qp()` / `from_qp()` with the new `qp`
  extra.
- A fourth backend, `limix` (`LimiXBarDistribution`): LimiX-2's 5,000-bucket
  densities, on the uniform feature layer. LimiX is not on PyPI; the
  `limix` extra installs its dependencies and the backend loads its code from
  a checkout (`$LAZY_LIMIX_SRC`) or a `pip install` of the repository, under
  private module names. Its feature preprocessing is fitted on the context
  alone and its positional embedding has its own generator, so a query's
  answer no longer depends on the other queries in its chunk (upstream's does:
  its global generator is advanced by an amount set by the chunk's size). A
  ported key/value cache (`kv_cache`, default on) runs the context through the
  network once, at fit. `ContextSizeWarning` above 20,000 unbagged context
  rows. Built with StableAI LimiX.
- An `ImportNameWarning` at `import lazy` when the unrelated PyPI package
  `lazy`, which installs the same import name, is in the environment too.
- Features may be given as NumPy arrays, structured or record arrays, pandas
  DataFrames, astropy Tables or any object with `to_pandas()`. Missing values
  are `NaN` and pass through to each model's own handling; infinities and
  non-numeric columns are rejected with the offending columns named.
- An introductory tutorial notebook, rendered in the docs with buttons to open
  it in Colab or on GitHub. Its executed copy lives on the `tutorials` branch.
- A **Supported models** page in the docs: each model's weights, parameter
  count, licence, measured cost on GPU and CPU, and hardware needs.
- `lazy.PerformanceWarning` at `fit` when `device="auto"` finds no GPU for a
  model that is slow on a CPU (TabPFN, LimiX-2, TabFM), suggesting TabICL.
- Every `lazy.metrics` function that takes `z_grid` also takes a `Grid`, and
  then scores it by its own normalisation. New `metrics.per_object_scores`
  and `metrics.summarize_scores`, for building the summary from pieces.
- `scale="1+z" | "none"` on `point_metrics`, `summarize` and `evaluate`: the
  default keeps the photo-z convention (and DC1's numbers); `"none"` uses
  plain residuals, for other targets. Summary tables gain a `scale` column.
- `random_state=None` draws a fresh seed at `fit` and records it as
  `random_state_` and in `provenance_`.

- `diagnostic_panel`, `plot_nz` and `plot_pdfs` take a `Grid` (or
  `bin_edges=`) and draw native histogram grids exactly, framed on the data;
  `plot_residuals(scale="none")` for targets other than redshift.
### Changed

- The docs use the Read the Docs theme.
- TabICL's native grid extends 25% of the training range on each side (1,500
  bins), no longer clips at zero, and `predict_proba` on it warns when a row
  puts more than 1% of its probability outside it.
- TabPFN's bucket borders and TabICL's target scaling are computed in float64,
  so a narrow target on a large offset keeps its resolution. Densities move at
  the float32-rounding level (at most 3e-5 relative for TabPFN, 5e-4 for
  TabICL); no peak moves.
- TabFM no longer claims bit-exact chunking and caching on a GPU, where it
  runs in bfloat16 and densities can differ by a few per cent of the peak.
- A missing LimiX dependency (torch, einops, kditransform, nvtx, triton)
  raises an `ImportError` naming it and both install steps; triton's says it
  is Linux-only.
- `use_style` leaves `figure.dpi` alone (figures save at 300 dpi still), and
  `verify_style` warns rather than raises when the paper font is missing
  (`strict_font=True` to raise).
- Files already cached under the old `~/.cache/lazy-photoz` are used, with a
  one-time warning suggesting you move them.
- `LazyModel()` defaults to TabPFN, and TabPFN to v3.5.
- A cached checkpoint loads without contacting the Hugging Face Hub, so there
  is no network round trip and no "unauthenticated requests" notice; the
  TabICL checkpoint is now pinned to a Hub commit like the others.
- `predict`, `score` and `evaluate` work through the rows a block at a time
  (about 256 MB of densities per block), so memory stays bounded on large
  native grids; results are unchanged.
- The package is for any continuous target, not only redshift, and its
  generic API says so: `RedshiftGrid` is now `Grid` and `BasePhotoZEstimator`
  is `BaseDensityRegressor`; parameters that took redshifts take `values`,
  `plot_pdfs(n_galaxies=)` is `n_objects=`, and progress bars count rows.
  Docstrings speak of the target, keeping redshift for the photo-z tools
  (`datasets`, `selection`, and the point metrics' `1 + z` scaling).
- The distribution is named `lazy-tfm` (`pip install lazy-tfm`); the import
  name stays `lazy`. The benchmark-catalogue cache moved from
  `~/.cache/lazy-photoz` to `~/.cache/lazy-tfm` (move an existing cache there,
  or point `LAZY_DATA_HOME` at it).
- `LazyModel` builds its backend at `fit`, as the fitted attribute
  `estimator_`, rather than in `__init__`. An unknown backend name or parameter
  is reported at `fit`, and `set_params` rejects unknown parameter names.
- `TabICLQuantile` runs on the uniform feature layer: its key/value cache is
  on by default (`kv_cache`, exact), `transforms` map onto its
  `norm_methods`, `bag_size` is scaffolded (one regressor per bag, quantile
  functions averaged), and its default grid is its native one (1,000 bins over
  the training redshifts).
- `TabPFNBarDistribution` runs on the uniform feature layer. `kv_cache`
  (default on) replaces `fit_mode` and caches at full precision, so it is
  exact; upstream's int8 cache, which shifts densities by up to about half a
  per cent and which earlier `fit_mode="fit_with_cache"` runs used, is
  `kv_cache="int8"`. `transforms` map onto its `PREPROCESS_TRANSFORMS`,
  `bag_size` onto its per-member `SUBSAMPLE_SAMPLES`. Its default grid is its
  native one: the bar distribution's buckets, in full.
- `TabFMHistogram` runs on the uniform feature layer. `kv_cache` (default on:
  the streaming prefill/decode path, falling back with a warning) replaces
  `inference`; `transforms` map onto its `norm_methods` (others scaffolded as
  hierarchies of their own, so `transforms="limix"` reproduces the paper's
  TabFM-with-LimiX-transforms runs), `bag_size` onto its `max_num_rows`.
  Its equal-mass bins now span the constructor grid's range or the training
  redshifts', not the grid a prediction happens to be asked on; pass
  `z_grid=DC1_GRID` to reproduce earlier runs. Dithers form a mixture, and the
  default grid is the union of their edges.
- The code follows the Google Python Style Guide, with Google-style
  docstrings throughout; scikit-learn's `X` and `y` keep their names.
- `feature_names_in_` follows scikit-learn: it is set only when the features
  have string column names, and a named/unnamed mismatch at prediction time is
  a warning (columns used by position) rather than an error.
- `Catalog.build_features` is now the module-level function
  `lazy.datasets.build_features`, with the same arguments.
- One-letter public parameters have descriptive names:
  `Grid.bin_index(values)`, `tabfm.quantile_edges(values, ...)`,
  `plotting.plot_pdfs(..., n_objects=...)`, `style.set_palette(n_colors=...)`,
  `style.better_step(bin_edges, heights, ...)`,
  `style.binned_quantiles(x_values, y_values, ..., percentiles=...)` and
  `style.running_median(ax, x_values, y_values, ...)`.

### Fixed

- TabFM fits tied, discrete, zero-inflated and constant targets (it raised
  `IndexError`), and clips training targets outside its `z_grid` with a
  warning. TabPFN fits a constant target.
- Repeated entries in `transforms` keep their weight on TabPFN and TabFM;
  TabICL rejects them, as upstream would run them as identical members.
- `kv_cache="int8"` or `"fp8"` on TabPFN v2.x raises instead of silently
  running at full precision.
- The "pip install lazy-tfm[...]" hint is given only when the backend package
  itself is missing; other import errors come through unchanged.
- A fitted LimiX-2 model unpickles in a fresh process, re-resolving
  `device="auto"` and its checkpoint; its key/value-cache memory check no
  longer counts existing caches twice, and members whose cache fits keep it.
  A target whose spread float64 cannot resolve against its mean raises a
  clear error.
- Parallel downloads into one data home no longer collide, downloads time out
  instead of hanging, and a cached file of the wrong size is fetched again.
- `build_features` keeps the input's index.
- `plot_zphot_ztrue` works for negative and large targets and small samples;
  `plot_pdfs` draws a single PDF; `save(fig, "model.v2")` writes
  `model.v2.png`.
- `Grid.from_centers` and `as_grid` refuse unevenly spaced centres, which they
  used to move silently; use `Grid.from_edges` for those.
- An unfitted model raises scikit-learn's `NotFittedError` from every method.
- `score` and `evaluate` check the targets (finite, one per row) and the
  point-estimate `method` before running the model; NaN targets used to give a
  plausible, wrong score.
- Zero-row inputs: `fit` raises scikit-learn's error; predictions return
  correctly shaped empty results.
- `LazyModel.set_params(model=...)` keeps the settings the new backend also
  takes, so a `GridSearchCV` over backends no longer resets them, and
  attributes read after `set_params` show the new values.
- `n_estimators`, `bag_size`, `random_state` and `chunk_size` accept NumPy
  numbers; `device` accepts a `torch.device` and rejects unknown values
  clearly; an unknown `version` raises `ValueError` listing the pinned ones.
- `ContextSizeWarning` also fires when bags are larger than a model's limit,
  and a warning flags bags under 10 rows (as from `bag_size=1` meaning `1.0`).
- The `power` transform passes constant and all-NaN columns through; indexing
  a distribution with `ancil` by an integer works; `Grid.rebin` validates its
  input; `HistogramDistribution.ppf` at 0 and 1 stays inside the support;
  `Grid`'s hash agrees with its equality; feature-name warnings point at the
  caller's line.
- TabFM's `inference="predict_proba"` path (the PyPI `tabfm` release) now
  honours `chunk_size`. It used to pass every query row to upstream
  `predict_proba` at once, so peak memory grew with the query set. The
  streaming path is bounded by `query_block_rows` and `decode_chunk_rows`, and
  its documentation now says so. The chunking test checks that chunks are really
  formed.

[Unreleased]: https://github.com/biprateep/lazy-tfm/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/biprateep/lazy-tfm/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/biprateep/lazy-tfm/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/biprateep/lazy-tfm/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/biprateep/lazy-tfm/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/biprateep/lazy-tfm/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/biprateep/lazy-tfm/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/biprateep/lazy-tfm/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/biprateep/lazy-tfm/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/biprateep/lazy-tfm/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/biprateep/lazy-tfm/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/biprateep/lazy-tfm/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/biprateep/lazy-tfm/releases/tag/v0.1.0
