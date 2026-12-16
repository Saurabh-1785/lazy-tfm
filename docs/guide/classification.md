# Classification

A model that predicts a distribution over numbers can also predict one over
classes: the class probabilities. LAZY reads a target as classes when its
values say so, and every model then answers with the probability of each
class instead of a density.

```{note}
TabPFN v3.5, TabICLv2, TabFM, Causilo, Kumo Tabular and LimiX-2 all
classify ([#695](https://github.com/biprateep/lazy-tfm/issues/695)). Only
TabPFN v2 to v3 lack classifier checkpoints yet: fitting them on classes
raises `NotImplementedError` before any weights load, except on a boolean
target, which they regress on as 0 and 1, as before, with a `FutureWarning`.
Pass `task="regression"` to fit numbers as numbers.
```

## Which models classify

Each backend that classifies runs its upstream classifier at upstream's own
recipe (or, for LimiX-2, LAZY's 8-member LimiX preprocessing recipe after
upstream's context `MinMaxScaler`), so that its probabilities match upstream's
with the same members, seed and rows.

| Model | Versions | Classes | Members combined | Classes per member |
| ----- | -------- | ------- | ---------------- | ------------------ |
| TabICL | v2 | 10, and more by upstream's hierarchy | Logits averaged, then a softmax at temperature 0.9 | Shifted cyclically |
| TabPFN | v3.5, v3.5-fast | 160 | Probabilities averaged, each a softmax at temperature 1 | Permuted at random |
| TabFM | v1.0, v1.1 | 10 | Logits averaged, then a softmax at temperature 0.9 | Shifted cyclically |
| Causilo | v1.0, v1.5 | 10, and more by upstream ECOC | Logits averaged, then softmax (v1.0/v1.5 native), or ECOC probabilities | Permuted or shifted per member |
| Kumo Tabular | v1-small, v1-medium, v1-large | 10, and more by upstream ECOC | Logits (native) or log-probabilities (ECOC) averaged, then softmax | Shifted cyclically |
| LimiX-2 | v2 | 10 | Softmaxes at temperature 0.9 averaged | Balanced permutations |

TabICL, Causilo and Kumo Tabular classify with separate weights of their own
(listed as `<version>:classifier` in `lazy models`, and fetched beside the
regressor by `lazy download`; see {doc}`../installation`). TabPFN v3.5, TabFM
and LimiX-2 classify with the same checkpoint file they use for regression, so
no second file downloads. LimiX-2 applies upstream's context-fitted
`MinMaxScaler`, balanced class permutations, and softmax averaging at
temperature 0.9 over LAZY's 8-member LimiX preprocessing recipe rather than
upstream's 32-member classification configurations (see {doc}`../models/limix`).

Past ten classes, TabICL predicts with upstream's hierarchy of classifiers
(without the key/value cache; `provenance_["tabicl"]["hierarchical"]` records
it), while Causilo and Kumo Tabular switch to upstream error-correcting output
codes (`ECOC`, recorded in `provenance_["causilo"]["ecoc"]` and
`provenance_["kumo"]["ecoc"]`). `softmax_temperature` sets the softmax
temperature on TabICL, TabPFN v3.5, TabFM and LimiX-2; Causilo and Kumo have
no logit temperature and refuse values other than `"auto"`. Upstream's
`balance_probabilities` on TabPFN stays off. TabPFN's v2 to v3 have
classifiers of their own, each a separate checkpoint that is not pinned yet: on
classes they refuse before loading, and the error names the versions that
classify.

`class_shuffle=False` turns off each member's class permutation or shift across
all six classifying backends. An ensemble of groups, bagged or of several
transforms, averages the groups' probabilities, weighted by their members, as
it averages densities.

## When a target is read as classes

The `task` parameter, which every model takes, decides. `"regression"` and
`"classification"` are taken as given. The default, `"auto"`, reads classes
only from a target whose type says so:

| Target | Read as |
| ------ | ------- |
| Strings or bytes, a pandas categorical (of numbers too), or an `object` array of anything but numbers | Classes, sorted (a categorical keeps its own order) |
| Strings or bytes that all parse as finite numbers, such as `"1.5"` | Those numbers, with a warning that suggests `task="classification"` |
| An ordered pandas categorical | Ordered classes (ordinal), in the categories' order |
| Booleans | Two classes, with a `FutureWarning`, on a model that classifies; until a model does, the regression on 0 and 1 of LAZY 0.7, with a `FutureWarning` that it will change |
| Integers | Numbers. With at most 20 distinct values in at least 20 times as many rows, a warning suggests `task="classification"` |
| Floats | Numbers |

Integers stay numbers because a count, an age in years or a redshift bin is
as often a quantity as a label; the warning names the classifier for the
cases that are labels. A label missing from the target (`None`, `NaN`)
raises.

## What a classifier returns

After `fit`, `classes_` holds the labels in the order of every array of
probabilities, and `task_` the task that was read.

| Method | Returns |
| ------ | ------- |
| `predict` | Each row's most probable label. |
| `predict_proba` | Each class's probability, shape `(n_samples, n_classes)`, in the order of `classes_`. |
| `predict_log_proba` | Their logarithms. |
| `predict_distribution` | A {class}`~lazy.distributions.CategoricalDistribution`: the probabilities with their labels, the mode, the entropy, sampling and credible sets; an ordinal one adds the CDF, quantiles and the PIT. |
| `predict_set` | Each row's credible set, the most probable classes until their probability reaches `coverage`, as a boolean mask of shape `(n_samples, n_classes)`. |
| `score` | Minus the class CDE loss, {func}`~lazy.metrics.class_cde_loss`, so higher is better. |
| `evaluate` | The class scores below, as one row of a table. |

The methods that need numbers (`predict_pdf`, `predict_cdf`,
`predict_quantiles`, `predict_interval`, `predict_pit`) raise `TypeError` on
a nominal classifier. On an **ordered** classifier (fitted on an ordered pandas
categorical, `ordered_ is True`), `predict(method="median")`,
`predict_quantiles`, `predict_interval`, `predict_cdf`, and seeded
`predict_pit(..., random_state=...)` are defined directly from the ordered
cumulative probabilities.

A context of one class needs no model: every row is that class with
probability 1, and no weights load. A model takes a limited number of
classes, which each backend lists, by version, in its `max_classes`; by
default (`class_extension="auto"`), a backend in `many_classes` extends past
that limit with its upstream method and any other fails before weights load,
naming backends that take as many. Pass `class_extension="ecoc"` to override
with LAZY's shared base-`M` error-correcting output codes for any classifying
backend (`provenance_["lazy_ecoc"]` records `max_classes` and `n_tasks`).

## Scores

The class CDE loss is the CDE loss (see {doc}`distributions`) under the
counting measure: $\sum_k p_k^2 - 2 p_y$, which is the Brier score less 1. It
is the score that ranks models in the same way the density CDE loss does,
and is minus `score`. {mod}`lazy.metrics` has its companions, each lower
being better except the accuracies:

| Score | Function | Notes |
| ----- | -------- | ----- |
| Class CDE loss | {func}`~lazy.metrics.class_cde_loss` | Brier minus 1. |
| Brier score | {func}`~lazy.metrics.brier_score` | $\sum_k (p_k - [k = y])^2$, scikit-learn's with `scale_by_half=False`. |
| Log loss | {func}`~lazy.metrics.log_loss` | The NLL's counterpart, the probability floored at `1e-12`. |
| Ranked probability score | {func}`~lazy.metrics.ranked_probability_score` | The CRPS's counterpart, for ordered classes only. |
| Accuracy | {func}`~lazy.metrics.accuracy` | Of the most probable class. |
| Balanced accuracy | {func}`~lazy.metrics.balanced_accuracy` | The mean of each true class's recall. |
| Expected calibration error | {func}`~lazy.metrics.expected_calibration_error` | Of the top class, in 15 bins of equal counts. |

{func}`~lazy.metrics.summarize_classes` tabulates them all, and
{func}`~lazy.metrics.density_scorer` scores a classifier with the
counterpart of the density score it names. A test label that the context
never held raises, unless `unseen="floor"` scores it as a class of
probability 0, with a warning.

## With scikit-learn

{class}`~lazy.models.lazy_model.LazyClassifier` is
{class}`~lazy.models.lazy_model.LazyModel` with `task="classification"`,
tagged as a classifier before it is fitted. scikit-learn's tools then treat
it as one: {func}`~sklearn.model_selection.cross_val_score` splits it in
stratified folds, and the meta-estimators that need a classifier take it.
Its `score` is minus the class CDE loss, not the accuracy of scikit-learn's
classifiers; pass `scoring="accuracy"` for that.

```python
import lazy

model = lazy.LazyClassifier("tabpfn", n_estimators=4)
```

## Ensembles of classifiers

A model's ensemble averages its members' probabilities, weighted as it
weights their densities. A bagged member (`bag_size`) draws its rows
stratified by class: every bag holds as many classes as it has room for, the
largest first, and otherwise the classes' shares of the context. Like a model's columns, its classes can be presented in a
different order to each member: `class_shuffle=True`, the default, lets
each backend permute the classes per member as its own classifier does, and
`provenance_` records the setting.

A pool of models, {class}`~lazy.models.ensemble.LazyEnsembleModel`, also
classifies (`task="auto"`, `"classification"`, or wrapping class-capable
members). `"geometric"` (the default) pools member probabilities directly in
log space and `"linear"` averages them on the class simplex without any
grid; `"quantile"` is refused (for ordered classes, averaging class CDFs
equals `"linear"`). `LazyPipeline` preserves classification end-to-end,
forwarding `random_state` in `predict_pit`, keeping integer targets compatible
with {class}`~lazy.Tabularizer` feature selection, training adaptive reducers
({class}`~lazy.encoders.AdaptiveReducer`) through classifiers with stratified
splits and `"log_loss"`, `"brier"`, or ordinal `"rps"` objectives, and
supporting {class}`~lazy.encoders.Network` trainers such as
{class}`~lazy.encoders.Supervised` directly on class targets.

## Prior adjustment, recalibration and conformal sets

By default, every classifier predicts under the class frequencies of its
training context (`class_prior="context"`). Every backend, `LazyModel`,
`LazyClassifier`, and `LazyEnsembleModel` accepts `class_prior`: `"uniform"`, a
mapping `{label: weight}`, or a sequence of weights matching `classes_` applies
Bayes' rule $p'(k \mid x) \propto p(k \mid x)\, w_k / p_{\text{context}}(k)$
at prediction time with no refitting.

{mod}`lazy.calibration` provides post-fit logit recalibration, unsupervised
label-shift adaptation ([#300](https://github.com/biprateep/lazy-tfm/issues/300)),
and split-conformal prediction sets:

* {class}`~lazy.calibration.CalibratedClassifier` (or
  {meth}`~lazy.calibration.CalibratedClassifier.from_fitted`) wraps a
  classifier (keep `class_prior="context"` on the wrapped estimator so
  recalibration precedes prior reweighting).
* `calibrate(X_cal, y_cal)` fits temperature scaling (`"temperature"`),
  bias-corrected temperature scaling (`"bcts"`), or diagonal vector scaling
  (`"vector"`) by convex cross-entropy, and stores split-conformal scores
  (`"aps"` or `"lac"`).
* `adapt(X_target)` runs Saerens-Latinne-Decaestecker MLLS EM on calibrated
  source posteriors to store fixed per-class Bayes weights, keeping later
  row predictions independent of query chunking.
* `predict_set(X_test, coverage=0.95)` computes finite-sample split-conformal
  sets (`conformal_threshold`, `conformal_set`) when calibrated, or falls back
  to model credible sets otherwise.

## Interpretability for classifiers

{func}`lazy.interp.explain`, {func}`~lazy.interp.buildup`, and
{func}`~lazy.interp.explain_context` support classifiers across removal,
permutation, and gradient methods (`"shapley"`, `"loco"`, `"permutation"`,
`"gradient"`, `"integrated_gradients"`, and context `"loo"` and `"gradient"`),
using {data}`~lazy.interp.CLASS_METRICS` (`"cde_loss"`, `"brier"`,
`"log_loss"`, `"rps"`) or {data}`~lazy.interp.CLASS_PREDICTIONS`
(`"p_true"`, `"p:<label>"`). Gradient attributions work across all six
classifying backends, `LazyClassifier` (including `class_prior`),
`LazyEnsembleModel` (`"linear"` and `"geometric"` pooling), and
`LazyPipeline`, except for three multi-class extensions that raise
`NotImplementedError` ([#695](https://github.com/biprateep/lazy-tfm/issues/695)):
TabICL hierarchical classification (past 10 classes), Causilo upstream ECOC
(past 10 classes), and LAZY's opt-in `class_extension="ecoc"` past
`max_classes`. Plots of continuous densities on a grid
({func}`~lazy.plotting.plot_buildup`,
{func}`~lazy.plotting.plot_context_density`) still raise `TypeError`.
