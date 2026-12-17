# Interpretability

{func}`lazy.interp.explain` measures which features a model's predicted
distributions rely on. Its removal methods need only `fit` and
`predict_distribution`, so they work the same on every backend, and on a pool
of them; its gradient methods need a backend's differentiable forward pass.
{func}`lazy.interp.explain_context` measures which context rows they rely on
(see [Context rows](#context-rows)).

```python
from lazy import interp

explanation = interp.explain(model, X_test, y_test, X_train, y_train)
explanation.importance()   # one row per feature, one column per metric
explanation.table()        # one row per explained row
```

The table keeps the index of `X_test`. When the columns of `X_test` have
names, the tables that `explain` passes to the model, and to the steps of a
pipeline, keep the labels of their rows too, those of `X_test` and of
`X_train`, so a step can look a row up by its label. A shuffled or masked copy of a row keeps that row's label, so the
labels of such a table can repeat. `explain_context` passes its tables with
the labels of their rows in the same way.

The rows to explain should not be rows of the context. A model recognizes its
context rows and predicts their targets whatever the features, so every
feature would look less important than it is.

A pipeline whose `Tabularizer` kept a trained adaptive network (see
{doc}`adapter`) fitted its model on the rows of the context that
`context_rows_` lists, by position, not on the training queries. A method
that keeps the fitted pipeline, a gradient method or one with `exact=False`,
needs the context its model was fitted on, so give it those rows:

```python
rows = model[0].context_rows_
interp.explain(
    model, X_test, y_test, X_train.iloc[rows], np.asarray(y_train)[rows],
    method="gradient",
)
```

A method that refits the pipeline takes the whole context: its refit trains
the network again and fits the rest on the rows that the new network leaves.
An ensemble's members whose reducers have other `random_state`s split the
rows otherwise, and their models read other rows. A refit at a stage
(`at="tabularizer"`) then fits each member's rest on the rows that every
member leaves, fewer than any one leaves, and warns with their share; and no
one context is every fitted member's, so a method that keeps the fitted
ensemble has no context to take, and its error says so. Leave the reducers'
`random_state` at its default, or give every member the same, for the
members to read the same rows.

## What is attributed

A point prediction hides the features that change only the spread of a
distribution. `explain` therefore attributes a score of each row's predicted
distribution $\hat p_i$, given the true target $y_i$. By default it is the
CDE loss, the score that `model.score` reports. `metric` names another
metric, or a list of them:

| Metric | Value | Units |
| ------ | ----- | ----- |
| `"cde_loss"` | $2\hat p_i(y_i) - \int \hat p_i(y)^2\,dy$ | the target's inverse |
| `"crps"` | $-\mathrm{CRPS}(\hat p_i, y_i)$ | the target's |
| `"nll"` | $\log \hat p_i(y_i)$ | nats |
| `"mean"` | $\mathrm{E}_{\hat p_i}[y]$ | the target's |

```python
explanation = interp.explain(
    model, X_test, y_test, X_train, y_train, metric=["cde_loss", "nll", "mean"]
)
```

The scores come from the registry of {mod}`lazy.metrics`, which `score` and
`evaluate` use too, and are negated, so that a positive attribution means that
the feature improves the prediction. Each score is computed on one grid for
every feature set: the fitted model's grid by default, or `y_grid`
({doc}`distributions` defines the scores). The mean has no direction: a positive attribution raises the
prediction. `explanation.metrics` records each metric's name, units and whether
it has a direction.

For classifiers, `metric` takes names from {data}`lazy.interp.CLASS_METRICS`
(`"cde_loss"`, `"brier"`, `"log_loss"`, and `"rps"` for ordered classes) or
predicted probabilities from {data}`lazy.interp.CLASS_PREDICTIONS`
(`"p_true"`, or `"p:<label>"` for a single class). Removal methods
(`"shapley"`, `"loco"`, `"permutation"`), {func}`~lazy.interp.buildup`,
{func}`~lazy.interp.explain_context` (`"loo"` and `"gradient"`), and the
gradient methods (`"gradient"`, `"integrated_gradients"`) all support
classifiers across all six classifying backends, `LazyClassifier`,
`LazyEnsembleModel` (`"linear"` and `"geometric"` pooling), and `LazyPipeline`.
Multi-class extensions without a differentiable class pass (TabICL
hierarchical past 10 classes, Causilo upstream ECOC past 10 classes, and
`class_extension="ecoc"` past `max_classes`) raise `NotImplementedError` (see
{doc}`classification`).

`explanation.importance()` averages the attributions over the explained rows,
one column per metric. `signed=False` averages their absolute values instead,
for every metric: contributions to a prediction such as the mean cancel over
rows, so its signed importance can be near zero for a feature that moves each
row's prediction a lot. `uncertainty="bootstrap"` adds the columns
`<metric>_lower` and `<metric>_upper`, the 16% and 84% quantiles (`interval`)
of the importance over `n_resamples` resamples of the explained rows, drawn
with `seed`. `uncertainty="method"` gives the error of the method itself, the
rows fixed, from `explanation.draws`: `"permutation"` keeps each of its
`n_repeats` shuffles, sampled Shapley values each antithetic pair of
permutations, and integrated gradients of an even `n_steps` its two
half-step Riemann sums (see [Gradients](#gradients)). The interval is normal around the importance, with the
jackknife standard error over the draws, $\sqrt{(D-1)/D \sum_d
(\hat\imath_{-d} - \bar\imath)^2}$ for $D$ draws, where $\hat\imath_{-d}$
is the importance without draw $d$ and $\bar\imath$ their mean. For a
signed importance this is the standard deviation of the draws' row means over
$\sqrt{D}$, the error of their mean. Exact Shapley values, leave one out,
`"gradient"`, integrated gradients of an odd `n_steps` and the context
methods keep no draws, so they raise an error. The table's `attrs`
record the metrics, the sign and the source of the interval.

`explanation.plot()` draws the same numbers as horizontal bars, one panel per
metric, with the features in one order across the panels: by default the
first metric's, the largest absolute importance at the top. It takes the
arguments of `importance`, and `order`, `max_features` (15 by default),
`hide_zeros`, `scale`, and `ax` or `fig` to draw into. Its title names the
method, the stage, the levels and whether the importance is signed or
absolute; each panel's title names the metric, and its axis the units. A bar
over ten times the next puts its panel on a symmetric log scale
(`scale="auto"`). It returns the figure, its axes, the numbers drawn and a caption that states
what the bars and the error bars are:

```python
drawn = explanation.plot(["cde_loss", "nll"], uncertainty="bootstrap")
drawn.importance   # the numbers drawn, as importance() gives them
drawn.caption      # "... the 16–84% bootstrap interval over the 40 ..."
```

`kind="violin"` and `kind="beeswarm"` draw the explained rows themselves,
in the same panels and the same order, ranked by the same mean. A violin is
a Gaussian kernel density of a feature's attributions over the rows, with
Scott's bandwidth $h = \hat\sigma n^{-1/5}$, drawn over their range, with a
thick bar from their 25th to 75th percentile and the mean as a white dot.
On a symlog axis the density is estimated in the axis's coordinates,
$\hat f(t) = \frac{1}{nh}\sum_i \phi\big((t - T(a_i))/h\big)$ with $T$ the
axis's transform and $a_i$ row $i$'s attribution, so its shape is true to
the axis. A beeswarm draws one dot per row, spread across the feature's row
without overlap at the figure's final size, and squeezed together when the
dots would spill out of it; the rows whose attribution is exactly zero are a
short tick at zero, labelled with their count. With `scale="auto"`, a panel
of violins or dots is on a symlog axis when one feature's largest absolute
attribution over the rows is over ten times the median of the others' that
are not zero, and is linear up to that median. `color_by="value"` with `X=` the explained rows colours each dot by the
rank of its row's value of the feature among the explained rows, ties
sharing a rank, so a binary or a skewed column spans the colour map;
columns of items, groups and mixed columns are grey. `highlight=12` marks
explained row 12 in every kind, as a hollow bar, or as a dark diamond over
the violins or the dots.
Error bars and `example=` apply to bars only:

```python
drawn = explanation.plot("crps", kind="beeswarm", color_by="value", X=X_test)
```

`table` takes a metric's name, and the first metric by default.

## Removing a feature

Every removal method compares predictions with and without a feature, so it
must decide what the model predicts without it. The models are fitted by storing
their context, which makes the direct answer cheap: remove the feature's
column from the context and from the queries, and fit a clone of the model on
the columns that remain. One fit serves all the explained rows. We write
$v_i(S)$ for a metric of row $i$ when the model has only the features in
the set $S$.

This removal means the same on every backend. Setting a feature to `NaN` does
not: each model handles a missing value in its own way (see
{doc}`interface`).

For the empty set there is no column to fit on, so the model is fitted on one
column of standard normal noise. Its prediction is then the model's estimate
of the distribution of the target with no feature. A row's noise is drawn from
`random_state` and the row's position alone, so a row gets the same noise
whichever other rows are explained with it, and {func}`~lazy.interp.buildup`
gives a row the noise that `explain` gives it.

A {class}`~lazy.pipeline.LazyPipeline` can hold steps that learn from the
context, such as the reduction of a `Tabularizer`, which `reducer="mlp"`
trains through the model. By default (`exact=None`, which resolves to
`exact=False` where it can, as below), Shapley values and
`"loco"` keep the pipeline's fitted steps and refit only the model at its
end, on the steps' output, so nothing trains per feature set. A column of the
steps' output is dropped when every source column it reads is absent: one
source column for a scaler's column or a reduced column of one embedding,
and every column of the table for a reduced column of the table. A source
column opened into elements is absent when all its elements are. A column
that an adaptive reducer whose columns mix the sources reads goes in as
missing instead, in the context and the queries, since each of its columns
mixes every input column: a column of items as missing items, a tabular
column as `NaN`. A
reduced column stays while a source column it reads is present, even where
the absent ones leave it the same in every row. The pipeline must then be
fitted on `X_context` (the rows of `context_rows_` behind a trained adaptive
network). This default holds where each step keeps every output
column on one source column: a `Tabularizer` whose `remainder` is not a
transformer, and scikit-learn's scalers and `OrdinalEncoder`. A step of your
own opts in with a `keeps_sources` attribute that is `True`, a promise that
each output column reads only the input column of its name. Behind any other
step, such as a PCA or a `Normalizer`, which mix columns, on a pipeline that
is not fitted, and at a later stage, the default is `exact=True`. It fits a
clone of the whole pipeline on the columns that remain, which retrains every
step for every feature set. `explanation.exact` records the mode.

## The methods

### Shapley values

`method="shapley"` gives feature $j$ its average gain over every order in
which the $p$ features can be added:

$$
\phi_{ij} = \sum_{S \subseteq F \setminus \{j\}}
\frac{|S|!\,(p - |S| - 1)!}{p!}\,\bigl(v_i(S \cup \{j\}) - v_i(S)\bigr),
$$

where $F$ is the set of all features. The values of a row sum to what the
features add together, $\sum_j \phi_{ij} = v_i(F) - v_i(\varnothing)$, and
`explanation.full_values` and `explanation.base_values` hold the two terms.
Averaged over rows, the Shapley values of a loss are the SAGE values of
[Covert et al. (2020)](https://arxiv.org/abs/2004.00668).

With up to 10 features, `explain` evaluates all $2^p$ feature sets, which is
exact and takes $2^p$ fits. Above that, it samples orders of the features
(32 by default, set by `n_permutations`) and averages each feature's gain over
them. Each order is paired with its reverse, which makes the values exact
when no more than two features interact.

### Leave one covariate out

`method="loco"`, the default when a context is given (`method="auto"`; without
a context the default is `"permutation"`), gives feature $j$ what the metric loses when it alone is
removed, $v_i(F) - v_i(F \setminus \{j\})$, in $p + 1$ fits. A feature that
the others can stand in for gets little credit, even if the model relies on
it, so these values rank features as the Shapley values do only when the
features are independent.

### Permutation

`method="permutation"` shuffles the values of one feature among the explained
rows and gives the feature what the metric loses, averaged over
`n_repeats` shuffles. It keeps the fitted model and its context, needs no
refit and no context from the caller, and is what `explain` runs when no
context is given. A shuffled row can pair values that never occur together,
so the model is asked about rows unlike any in its context when features are
correlated.

### Gradients

The two gradient methods keep the fitted model, and take the derivatives of a
metric $s$ of row $x$ in its features through the model's forward pass.
Neither refits; both need the context the model was fitted on, as `X_context`
and `y_context` (the rows of `context_rows_` behind a trained adaptive
network). They check it: the pass's means must match `predict`'s to
1e-3 of the targets' scale (their standard deviation plus their absolute
mean). For a model in mixed precision on a GPU, its pass and `predict` round
along different paths, and the check allows 8 unit roundoffs of its type:
2^-8 of the scale in float16, 2^-5 in bfloat16, such as TabFM's (for an
ensemble, the coarsest of its members'). They compare the row with a baseline row
$b$, which stands in for no feature at all: the mean of `X_context` by
default, over the values it has, or the row that `baseline` gives.

A missing value, `NaN`, in the row or in the context, is read as `predict`
reads it. A missing value of the row has no gradient, so its attribution is 0.
Integrated gradients keep it missing along the whole path, so the values of
the row still sum to what the path adds. A gradient cannot credit the fact
that a value is missing; a removal method, such as permutation or leave one
covariate out, can. The differentiable passes of TabPFN, TabICL, TabFM, LimiX,
Kumo and Causilo read a missing value.
TabPFN v3.5 fills a missing value with its column's mean before it ranks the
column, so many missing values tie many context rows at the mean. The default
baseline is near that mean, and there the smoothed ranks depart most from the
exact ones (see [Models that rank their
inputs](#models-that-rank-their-inputs)).

`method="gradient"` multiplies the gradient at the row by the row's offset
from the baseline (gradient times input):

$$
\phi_{ij} = (x_{ij} - b_j)\,\frac{\partial s}{\partial x_j}(x_i).
$$

It costs one forward pass and one backward pass per metric. It is exact
for a metric that is linear in the features, and only a local view
otherwise.

`method="integrated_gradients"` averages the gradient along the straight path
from the baseline to the row, in $m$ steps (`n_steps`, 128 by default):

$$
\phi_{ij} = (x_{ij} - b_j)\,\frac{1}{m}\sum_{k=1}^{m}
\frac{\partial s}{\partial x_j}\Bigl(b + \tfrac{k}{m}\,(x_i - b)\Bigr).
$$

The sum approximates the integral of the gradient along the path, so the
values of a row sum to what the path adds,
$\sum_j \phi_{ij} \approx s(x_i) - s(b)$, with an error that falls as $1/m$.
`explanation.full_values` and `explanation.base_values` hold the two terms,
and `explanation.sum_error` their difference from the sum, which shows whether
`n_steps` is enough. The cost is $m$ times that of `"gradient"`.

The context takes no gradient in either method, so every backend encodes the
context once, without autograd, and the graph of a pass holds the points of
the rows explained alone: TabPFN, TabICL, Kumo and Causilo through upstream's
cache of attention keys and values, TabFM through upstream's prefill and
decode, and LimiX through lazy's own cache of its layers. `kv_cache=False` turns this off.
On a 16 GB GPU, one row's `method="gradient"` through a `Tabularizer` of
images and text then TabPFN v3.5 peaks at 4.3 GiB of GPU memory against 250
context rows, 7.3 GiB against 1,000 and 10.0 GiB against 3,000; without the
cache, 2,000 context rows did not fit in 59 GiB. TabICL peaks at 6.9 GiB
against 1,000 context rows and 13.4 GiB against 3,000; without the cache,
1,000 did not fit in the GPU's memory. On a table of 10 numeric columns, with
GPU memory capped at 13.5 GiB, one row's gradient against 3,000 context rows
peaks at 8.3 GiB with TabFM in float32, 1.7 GiB with Kumo, and 5.8 GiB with
LimiX-2, 5.1 GiB of it the model and the caches its fit keeps (4.3 and 4.0
GiB under `transforms=("none",)`); without the cache, 1,000 rows did
not fit with TabFM or Kumo, nor 250 with LimiX. `explain_context`
differentiates with respect to the context, so it holds the context on the
graph.

For an even $m$, the gradients at the points of odd $k$ and those at the
points of even $k$ each make the sum with $m/2$ steps, $\phi^{\mathrm{odd}}_{ij}$
and $\phi^{\mathrm{even}}_{ij}$, at no extra pass, and `explanation.draws`
keeps the two, whose mean is $\phi^{(m)}_{ij}$. A right Riemann sum's error is
$c/m$ to first order, so halving the steps doubles it, and Richardson's
extrapolation gives the error of $\phi^{(m)}$ as
$(\phi^{(m)} - \phi^{\mathrm{even}}) / (2^1 - 1)
= (\phi^{\mathrm{odd}} - \phi^{\mathrm{even}}) / 2$, half the gap between the
two. `importance(uncertainty="method")` turns it into error bars: the
jackknife over two draws is half their gap. The two half-sums are not
independent samples, so their spread estimates the quadrature error, not a
sampling error. On a model that ranks its inputs, both sums are of the same
smoothed model.

### When the sum error stays large

`explanation.sum_error` is the check of every attribution by integrated
gradients. On the real weights of each backend (200 context rows of 4
lognormal columns, 6 rows explained from the context mean, on a CPU, as
[#398](https://github.com/biprateep/lazy-tfm/issues/398#issuecomment-7525503647)
records), the error summed over the rows was at most 1.4% of the gain at 128
steps, for the CRPS, the NLL and the mean, on TabPFN and LimiX-2. Three cases
converge more slowly, or not at all.

- **The NLL of a distribution with bounded support.** The quantile
  distributions of TabICL and Kumo Tabular have no density outside their
  knots and one spacing of tail. Where the truth lies outside, the NLL is
  clipped at $-\log 10^{-12} \approx 27.63$
  (`lazy.metrics.NLL_DENSITY_FLOOR`), a constant without a gradient. Where
  the support reaches the truth along the path, $-\log p$ falls steeply, and
  a Riemann sum misses that fall at any `n_steps`. From the context mean,
  which predicts a narrow distribution, the NLL missed 57% to 95% of the gain,
  from 32 to 512 steps. A `base_values` of 27.63 for the NLL shows that the
  baseline scores the floor. The CRPS and the mean converge on these models:
  at 128 steps, 0.8% and 0.04% on TabICL, and 1.6% to 3.4% and 0.01% on Kumo
  Tabular.
- **Steep transitions.** TabFM's prediction can change within a small part
  of the path: in one row, the predicted mean rose from 2.24 to 6.33 within a
  tenth of it. The gradient is right, but 32 steps would miss most of the turn: the
  CRPS error of TabFM v1.0 was 85% of the gain at 32 steps, 10% at 128 and
  0.6% at 512; that of v1.1 was 12% at 128.
  Give TabFM several hundred steps.
- **Sorted quantiles.** Kumo Tabular sorts its quantiles, and the order of
  its raw quantiles changes many times along a path. The CRPS then has a
  gradient that changes at each swap, and its error falls slowly and
  unevenly with `n_steps`. The mean barely depends on the order, and
  converges.

### Models that rank their inputs

TabPFN v3.5 (`version="v3.5"` and `"v3.5-fast"`) feeds its network, beside
each standardized value, the value's midrank among the context's values of its
column:

$$
r(v) = \operatorname{clip}\Bigl(\frac{1}{n}\sum_{k} m_k\,H(v - e_k),\;
r_{\min},\; r_{\max}\Bigr), \qquad
H(z) = \begin{cases} 0 & z < 0 \\ 1/2 & z = 0 \\ 1 & z > 0, \end{cases}
$$

where $e_k$ are the distinct context values of the column, $m_k$ the number of
context rows at each, and $n$ the number of context rows. A value outside
the context's range is held at the midrank of the nearest extreme,
$r_{\min} = m_1/(2n)$ and $r_{\max} = 1 - m_K/(2n)$ for the lowest and the
highest distinct values. Causilo 1.5 (`version="v1.5"`) ranks each value of
its view the same way, but holds none: its rank is 0 below the context's range
and 1 above it, $r_{\min} = 0$ and $r_{\max} = 1$. It ranks a value among
the present context values of its column only, so there $n$ is their number,
and a missing value has no rank.
The rank is a step function of the query: its gradient is zero between the
context values, and it jumps at each of them. A gradient misses those jumps,
and so does every step of integrated gradients. On TabPFN v3.5, integrated
gradients missed 9% to 36% of the gain on continuous data, and more on data
with many ties, at any `n_steps`.

For such a model, the gradient methods attribute a smoothed model instead.
Its rank of each query value replaces every step by a normal CDF $\Phi$:

$$
\tilde r(v) = \operatorname{clip}\Bigl(\frac{1}{n}\sum_{k} m_k\,
\Phi\Bigl(\frac{v - e_k}{h}\Bigr),\; r_{\min},\; r_{\max}\Bigr),
\qquad h = \max\Bigl(\min\Bigl(\frac{1}{2}, \frac{d}{2m}\Bigr)\,g,\;
\frac{s_{\max}}{2}\Bigr),
$$

where $g$ is the median gap between consecutive distinct context values of the
column, $d$ their number, $m$ is `n_steps` (1 for `"gradient"`), and
$s_{\max}$ is the largest step that the row's path takes in the values of this
column that the network ranks, between consecutive points from the baseline to
the row (0 for `"gradient"`). The ranks of the context rows stay exact.

A Riemann sum with spacing $s$ integrates a normal bump of width $h$ to within
$2e^{-2\pi^2 h^2/s^2}$ of its mass, 1.4% at $h = s/2$. When the values that
the network ranks are an affine function of the features, as when the features
are the model's own columns with `transforms=("none",)`, the path moves each
column in equal steps, and one step crosses about $d/m$ gaps or fewer, so
$h = dg/(2m)$ keeps $h \geq s/2$; at $h = g/2$ neighbouring steps overlap, and
$\tilde r$ is linear between context values to 1.4%. Anything nonlinear before
the network, such as a step of a pipeline, an encoder, or a transform that
lazy or the model's own package applies, makes the path straight in the
features but not in the ranked values: a column can move in uneven steps, and
one step can cross many context values. The term $s_{\max}/2$ keeps
$h \geq s/2$ wherever the ranked values move smoothly along the path, and so
$s_{\max}$ shrinks as $m$ grows. Each row has its own $h$ in each column, set by
its own path alone, and the same at every point of the path, the baseline
included. As $m$ grows, $h$ shrinks, and the smoothed model tends to the model
itself.

A column whose ranked values do not move smoothly does not converge. One case
is a column of float rounding noise, such as an embedding's column that is
constant up to rounding and that a `Tabularizer` passes unchanged, since its
sources fit within `n_columns`: its values jump between neighbouring points
of the path, and the network ranks that noise as any other column. A
`Tabularizer` that reduces its sources keeps no such column.

The longer the path's steps, the wider $h$, so the smoothing gap grows with
the baseline's distance from the context. A baseline far outside it, such as
padding tokens for a text encoder, gives the widest. On the test fakes of a
text encoder before TabPFN v3.5, from a baseline of padding tokens, the largest
gap was 1.09%, 0.56% and 0.17% of the largest gain at 128, 512 and 2,048
steps.

`explanation.full_values`, `base_values` and `sum_error` are then the smoothed
model's, and `explanation.smoothing_gap` holds each metric of the smoothed
model minus the model's own at each row; `full_values - smoothing_gap` are the
model's own metrics, those of `predict_distribution`. A value that many
context rows share is a large step, around which the smoothed model departs
most from the model itself, so `explain` warns when one value fills at least a
tenth of a column's context rows.

`explain_context` takes the gradient in the context rows, whose ranks set the
steps themselves. Smoothing the context's ranks changed TabPFN's predictions
by up to 1.29 standard deviations of the target on kin8nm, so it is not done:
its gradients go through the exact ranks and miss what they carry, and it
warns so.

### How far a gradient reaches

A gradient passes from the predicted density back through the model, and then
through each step before it. Each step has one gradient kind:

| Kind | Meaning | Examples |
|---|---|---|
| `differentiable` | The gradient passes. | a logarithm, a scaling, PCA, a power or quantile transform |
| `index_map` | The gradient passes to the input each output comes from. | a subset or a reordering of columns |
| `mask` | The gradient passes, and a masked input gets none. | an imputed value |
| `barrier` | The gradient stops at the step's output. | text hashing, a transformer that lazy does not know |

The model itself is differentiable when its fit applied no transform or clip
of the model's own package that its pass does not run: `transforms=("none",)`
and `outlier_threshold=None` always qualify, and so does any transform of the
vocabulary that lazy applies for the backend, such as `"quantile"` on TabPFN
or TabICL. On TabPFN, so do its own soft clip at any `outlier_threshold` and
v3.5's own recipe, its default, unless its members read subsets of the
columns (above 768): the pass adds the fingerprint, a hash of each row, and
softly clips the columns as `predict` does, and runs each member's transform
of the target. The fingerprint takes
no gradient. Along a path of integrated gradients, each point keeps its own
row's fingerprint, so the path moves the features alone. On TabICL, its own
recipe, its default, qualifies, and so does its own soft clip at any
`outlier_threshold`: the pass runs its `"none"` and `"power"` members and
its clip as `predict` does. A `"power"` member's Yeo-Johnson powers are the
fit's; for a context that moves, as in `explain_context` and the adaptive
reducer, they are fitted again, with the gradient of their fit from the
implicit function theorem. On TabFM, its own recipe, its default,
qualifies, and so does its own soft clip at any `outlier_threshold`: the pass
fits each classifier of the hierarchy on the context it is given, and runs
its `"none"` and `"power"` members, its clip and its members' subsets of the
columns as `predict` does, the powers with the gradient of their fit. On
Causilo 1.5, its own recipe, its default,
qualifies: the pass computes its three views of the columns on the graph,
flips the signs of each member's columns and target, and trims and averages
the members' quantiles as `predict` does. Its Gaussian ranks of the context
take no gradient, as they are steps; those of a query interpolate linearly
between the context's values, which the gradient reaches. On Kumo Tabular,
its own recipe, its default, qualifies, and so does its soft clip at any
`outlier_threshold`: the pass runs each member's transform (none, a power
transform, a robust scaling and a Gaussian rank transform) and the clip as
`predict` does, and trims and averages the members' quantiles. A `"power"`
member's Yeo-Johnson powers take the gradient of their fit, from the implicit
function theorem. A Gaussian rank is linear between its knots, as on
Causilo 1.5; rows of the context tied on a knot share its gradient equally,
and past 8,192 distinct values a context value that is not a knot is ranked
as a query value is. On LimiX-2, its
own recipe, its default, qualifies: the pass fits each member's pipeline
again on the context it is given and computes its quantile, power and SVD
steps on the graph, with upstream's values. On Causilo 1.0,
its own recipe qualifies too: the pass computes its four views of the
columns on the graph, gives each member its own order of the columns, and
averages the members' quantiles as `predict` does. A Yeo-Johnson power of
its power view takes the gradient of its fit, from the implicit function
theorem. The columns must be
numeric. `explain` refuses any other fit, and names what stands in the way.

In a {class}`~lazy.LazyPipeline`, lazy knows the forward of these fitted
scikit-learn transformers, read from their fitted parameters:
`StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`,
`PowerTransformer`, `QuantileTransformer`, `PCA`, `TruncatedSVD`,
`SimpleImputer` (a mask), `FunctionTransformer` with a numpy function such as
`np.log1p` or `np.arcsinh`, and `Pipeline` and `ColumnTransformer` of these.
The fitted parameters are constants: the gradient does not see how they
depend on the context.

A {class}`~lazy.Tabularizer` is entered column by column. Its reduction is
differentiable, and so are {class}`lazy.spectrum.Pretrained` (over fixed
spectral grids, with missing values filled linearly on the graph) and the
classical encoders of images and time series (`image_pixels`,
`image_statistics`, `time_statistics`, `time_power_spectrum`). The gradient
therefore reaches the pixels of an image or the values of a series or spectrum
when the items of a column have one shape. The value of such a column is the sum over its elements, and
`explanation.item_values` keeps the value of each element, such as a map over
the pixels:

```python
model = lazy.make_pipeline(
    lazy.Tabularizer({"cutout": "image_pixels"}), lazy.LazyModel(...)
)
explanation = interp.explain(
    model.fit(X_train, y_train), X_test, y_test, X_train, y_train,
    method="integrated_gradients",
)
explanation.item_values["cutout"]  # (n_metrics, n_rows, height, width, channels)
```

The networks of `lazy.time.Pretrained`, but Chronos-T5, also take series of
different lengths, and series with missing values. The series of a column
are padded on the left with `NaN` to the longest of the explained rows,
and the network reads a `NaN` as a missing value, whose attribution is 0.
`item_values` then has shape (n_metrics, n_rows, longest), and the
attributions of a series of `k` values, from its first finite value to its
last, are the last `k`:

```python
values = explanation.item_values["curve"]
own = values[:, row, -len(series):]  # one per value of the row's series
```

Integrated gradients keep a missing value missing along the whole path. The
baseline of a column of items is the mean of the context's items, value by
value, over the values that the context has. `explain` takes no gradient in
the context: it reads the context through the encoders' `transform`, with
their cache, and holds the items of the explained rows alone.

A network reads a bounded part of an item: the last values of a series, or
the first tokens of a text (see
[Pretrained encoders](encoders.md#pretrained-encoders)). A value before the
part read gets 0, because the network does not read it, not because it does
not matter; TimesFM alone reads the last finite value before the part, to
fill a missing value at its start. The tokens of a text after the part read
are not among those that get a value. The encoder's `transform` warns when it
cuts an item, and `explain` runs it on the context and on the explained rows
whenever it predicts them, so one call can warn several times: a gradient
method twice, a permutation once per prediction. Python's default filter
shows a warning repeated from one line once. The encoder's `forward`, which
takes the gradient in the explained rows, does not warn.

A token of a text has no gradient, but the vector that a network looks it up
as, its input embedding $e_j$, does. Every network of `lazy.text.Pretrained`
takes the input embeddings of the tokens it reads of each text, padded on the
right with `NaN` to the longest of the explained rows. The baseline of a
text keeps its special tokens and the prefix, such as E5's `"query: "`, and
puts the padding token's embedding $p$ in place of each of the text's own
tokens. Token $j$ then gets one value, summed over its vector:

$$
\phi_j = \sum_{h} (e_{jh} - b_{jh}) \, \frac{1}{m} \sum_{k=1}^{m}
\frac{\partial s}{\partial e_{jh}}\Big|_{b + \frac{k}{m}(e - b)},
\qquad b_j = \begin{cases} p & \text{a token of the text} \\
e_j & \text{a special or prefix token,} \end{cases}
$$

so a special or prefix token, which the baseline keeps, gets 0, and the
values of the text's own tokens sum to the metric's gain from the text of
padding tokens, to the error of the Riemann sum. `item_values` has shape
(n_metrics, n_rows, longest), in the order of the encoder's `token_spans`,
which locates each token in the text. `word_values` sums a row's values over
each word:

```python
encoder = model[0].encoders_["note"]
values = explanation.item_values["note"]  # (n_metrics, n_rows, longest)
words, sums = encoder.word_values(X_test["note"].iloc[row], values[0, row])
```

A step that is a barrier ends the attribution: its output columns become the
features. `explain` warns with the step's name and the reason, and lists them
in `explanation.barriers`. The classical encoders of text are barriers, since
characters have no gradient, as are {class}`lazy.spectrum.Statistics` (order
statistics and peak positions) and Chronos-T5, which reads each value of a
series as one of a set of tokens.
The other networks of `lazy.time.Pretrained` pass the gradient to each value of
a series, those of `lazy.spectrum.Pretrained` to each value of a spectrum, those
of `lazy.text.Pretrained` to each token of a text, and every network of
`lazy.image.Pretrained` to each pixel of an image of one size. For an image that
is not 8-bit, the gradient reaches its raw values through the stretch
({doc}`encoders`), behind augmentations too. A column of 8-bit images that an
augmentation makes float, such as `Rescale`, is a barrier, since its items as
they are given are not read as the encoder reads them. Behind augmentations, a
column whose items are padded or lack some values is a barrier too, since the
augmentations' forwards do not read the `NaN` that marks them: series of
different lengths or with missing values. A text augmentation is a barrier in
its own right, since words have no gradient. A scikit-learn transformer that lazy
does not know is a barrier too, although it still predicts as before.

### Stages

A *stage* is a table whose columns can be the features. `at` names one, and
`interp.stages(model)` lists those of a model, fitted or not:

| Stage | Its columns |
|---|---|
| `"input"` | The raw input, `X` itself. Every model has it. |
| a step's name, as `"scale"` | The output of that step of a {class}`~lazy.LazyPipeline`, the user's own steps included, named as the table it returns names them (`x0` onwards for a step that returns an array). A step of a pipeline at the end of a pipeline is `<pipeline>__<step>`. |
| `"<step>['<column>']"`, as `"tabularizer['poster']"` | The input of a {class}`~lazy.Tabularizer`, with the embedding of that column of items, before any reduction, in place of the items: its columns are `<column>__<name>`, as `poster__image_pixels_y0x0c0`. The other columns stay as the Tabularizer takes them. |
| `"<step>[*]"`, as `"tabularizer[*]"` | The encodings: the input of a Tabularizer with every column of items at its embedding, right after the encoders and before any reduction. The tabular columns stay raw. |
| the Tabularizer's own name, as `"tabularizer"` | The Tabularizer's output, which the model reads: the reduced embeddings, and the table's columns selected raw, `remainder__<column>`, by default. A column of the table reduced by a projection, as `table="reduce"` gives it, mixes the tabular columns, so it is a feature of its own. |

```python
interp.stages(model)
# ('input', "tabularizer['poster']", "tabularizer['tagline']",
#  'tabularizer[*]', 'tabularizer')
interp.explain(model, X_test, y_test, X_train, y_train, at="tabularizer[*]")
```

Every method takes every stage, and a name that is not a stage raises an
error that lists the stages. A removal method runs the model to the stage,
removes or permutes the stage's columns, and runs the rest: Shapley values
and `"loco"` refit the later steps and the model on the stage's columns, and
`"permutation"` keeps them fitted. At an embedding, the rest starts with the
Tabularizer, which reduces the embedding's columns that are present, refitted
for a removal method, or trained again through the model for a trained
reducer. A Tabularizer that a coalition leaves without a column of items
refits without it, each source it fits keeping its own
{class}`~lazy.Source`, its budget too; with no column of items at all, it reduces the table as it would
beside embeddings, or passes it unchanged where the table passes, and a
column of noise stands in if there is no table.

A gradient method takes the gradient in the stage's columns, so every later
step needs a forward; at an embedding, the Tabularizer's other columns of
items are entered as far as the gradient reaches. `explain_context` takes the
same stages for `"gradient"`. Without `at`, or with `at="input"`, a removal
method works on the raw columns, and a gradient method goes as far back as the
gradient reaches. `explanation.stage` records the stage, or `None` for the
input.

### Ensembles

A {class}`~lazy.LazyEnsembleModel` that pools densities (`"geometric"` or
`"linear"`) is one function of the input through every member. The gradient
methods take one backward pass from the pooled density, which gives each
member's path its share: a feature's value is the sum over the members, and
each member's barriers are reported under `<member>__<step>`. A member that
stops at a barrier of its own, without `at`, contributes that stage's columns
as features of their own, named `<member>__<column>`. A column of items is one
feature whatever its members' encoders. Its `item_values` add up over the
members into one entry where their elements line up: for seeded copies of one
pipeline, and for encoders that read each number of an item at its place, as
every image encoder reads the pixels of images of one size. Two networks of
text with other tokenizers read other tokens, so the column keeps an entry
per member, `<member>__<column>`.
`pooling="quantile"` has no differentiable pass.

The members of an ensemble may have different pipelines. A stage other than
the input means the same columns in every member only if the members are
alike up to it: each step before it has the same class and parameters, and so
does the stage's own step, or, at an embedding, the encoder and the
augmentations of each column of items it holds. Seeds, batch sizes, caches and
devices are not compared, so seeded copies of one pipeline are alike.
`interp.stages(ensemble)` lists the input and the stages up to which the
members are alike. A stage that every member has, but up to which two members
differ, raises an error that names the two members and the parameter. At a
stage, a column of every member is one feature: a removal method removes or
permutes it in every member at once. `explanation.n_members` records the
number of members, which the plots name in their titles, such as
`(ensemble of 2)`, for a model that ends in a
{class}`~lazy.models.ensemble.LazyEnsembleModel`, and is `None` otherwise.

## Granularity

By default each *source column*, a column of the raw input `X`, is one
feature at every stage, a tabular column and a column of items alike. A stage
may hold a source column as several columns: an image as its embedding's
columns, or as the reduced columns that come from it. They are one feature,
which a removal method removes or shuffles as a whole, and whose gradient
attribution is the sum of theirs:

| Stage | What one feature holds of an image column |
|---|---|
| `"input"` | its items |
| `"tabularizer['poster']"`, `"tabularizer[*]"` | the columns of its embedding |
| `"tabularizer"` | the reduced columns that come from it |
| a later step of scikit-learn's one-to-one kind, as a scaler | the same columns, scaled |

A step that scikit-learn does not mark as one-to-one makes columns that are
sources of their own. `expand` opens chosen source columns, where the stage
holds what it asks for:

```python
interp.explain(
    model, X_test, y_test, X_train, y_train,
    expand={"poster": ("elements", 16)},  # patches of 16 by 16 pixels
)
interp.explain(
    model, X_test, y_test, X_train, y_train,
    at="tabularizer[*]", expand={"tagline": "embedding"},
)
```

| `expand[column]` | Its features | Where |
|---|---|---|
| `"column"` (the default) | the column | any stage, but one whose reduced columns mix sources |
| `"elements"` | each element of its items, as `poster[0, 3, 1]` | where its items are arrays of numbers of one shape, such as images of one size |
| `("elements", patch)` | each patch, as `poster[0:16, 16:32]` | as above |
| `"embedding"` | each column of its embedding | `"<tabularizer>['<column>']"` and `"<tabularizer>[*]"` |
| `"components"` | each reduced column | the Tabularizer's output |

A patch spans `patch` elements along each leading axis, and the other axes
whole: an integer spans every axis but the last, the channels of an image,
or the one axis of a series, and a tuple gives a size per leading axis.
Items of two axes, such as grayscale images, need a tuple, since their last
axis may or may not hold channels. A
request that the stage cannot satisfy raises an error that says why: texts
have no fixed elements, nor have series of different lengths, so their
elements exist only per row, in `item_values`; and an embedding exists only at
an embedding's stage.

A removal method sets a left-out element to its mean over the context's
items, or over the explained rows for `"permutation"`, and refits on the
elements that are present. An item keeps its type: an 8-bit image stays
8-bit, its mean rounded to the nearest integer. The number of features grows with the elements, and
so does the cost of Shapley values and leave one out. `explain` warns when
they would fit the model more than 2,048 times, the fits of exact values of 11
features. A gradient method sums each element's attribution into its patch.

The columns of a module, and of an `"mlp"` network of the designs
`"shared"`, `"joint"` or `"linear"` ({doc}`adapter`), mix every input column:
the network reads all the embeddings and the tabular columns at once. When the
table passes unchanged, with `table="keep"`, it reads the embeddings alone,
and each tabular column passes beside it as its own feature. At that
Tabularizer's output each column of the network is a feature of its own by
default, the tabular ones included where the network reads them, and
`expand={column: "column"}` raises an error; attribute at `"tabularizer[*]"`
for a feature per source column. The fixed reduction (`"pca"`) keeps each
reduced column within one column's embedding, so the default holds there, and
so do the default design of `"mlp"`, `"separate"`, whose columns each read one
source, and a Tabularizer that kept its default reduction.

`Explanation.levels` records each feature's granularity: `"column"`,
`"element"`, `"patch"`, `"embedding"`, `"component"`, `"mixed"` (a column
of an adaptive reducer that reads every source; its bar reads
"(mixed)") or `"group"`, and
`Explanation.sources` each feature's source column. When `expand` opens a
column, `Explanation.columns` holds the column level too, each source column
one feature. For the gradient methods it is the sum of each source column's
features, exact by completeness. For the removal methods it is a second run
without `expand`: removing a whole column is not removing its parts one by
one, so the parts' values do not sum to the column's.

The title of {func}`lazy.plotting.plot_importance` names the levels, as
"Shapley values at the input, by column and patch". Its top row draws the
column level; below it, each opened column gets a row: a heat map of an
image's pixels or patches at the image's aspect, bars along a series, or
ranked bars of the reduced columns, or of an embedding's dimensions, of
largest importance, at most `max_expanded`. With `example=k` and
`items={"poster": images}`, a heat map draws row `k`'s own attributions over
its own image.
For a gradient method, `patch=8` sums the
attributions to each image's pixels (`Explanation.item_values`) into patches
of 8 by 8 pixels as it draws, and draws a row per image column. An encoder
that reads only a window of each image, as {class}`lazy.image.Pretrained`
crops the central square of an image that is not square, gives the pixels
outside none of the attribution: `explanation.crops` records the rows and
columns that it reads, and the captions of `plot_importance` and `plot_row`
name them. A column behind an augmentation that moves its pixels, such as a
crop or a turn, gets no window, nor does an entry of `item_values` kept per
member of an ensemble. Nor does a column with a block of statistics, the
default for images, as the block reads every pixel; `statistics=False`
restores the window.
{meth}`~lazy.interp.Explanation.patches` gives those patches as an
`Explanation` of their own, whose `importance()` and bootstrap interval
apply to each patch. A removal
method raises an error for `patch`: removing a patch is not removing its
pixels one by one, so the patch goes to `explain` as
`expand={"poster": ("elements", 8)}`.

The figures draw their text in matplotlib's sans-serif font, whether or not
{func}`lazy.plotting.use_style` has set the serif fonts of the paper style.

## Groups of features

`groups` treats several features, at the granularity that `expand` gives, as
one feature, which is removed, added or shuffled as a whole:

```python
interp.explain(
    model, X_test, y_test, X_train, y_train,
    groups={"colors": ["u-g", "g-r", "r-i"]},
)
```

{func}`lazy.interp.groups_by` gives a group per modality: every tabular
column, and the columns of items of each encoder's modality, such as
`"image"`. With it, each modality is one feature, at any stage whose features
are the source columns:

```python
groups = interp.groups_by(model, X_test)
# {'tabular': ['year', 'runtime'], 'image': ['poster'], 'text': ['tagline']}
interp.explain(model, X_test, y_test, X_train, y_train, groups=groups)
```

`groups_by(model, X_test, by="encoder")` gives a group per encoder instead:
the columns that one encoder reads, the same class with the same parameters,
named by its modality, class and the parameters that set what it computes,
such as `"text: Pretrained(bge-small-en-v1.5)"`. The members of an ensemble
must read each column with the same encoder, or it raises an error.

At the output of an adaptive reducer whose columns mix every source, no
column belongs to one source column, so a group of source columns raises an
error there: group at the input or at `"tabularizer[*]"`. When the table
passes unchanged, its columns pass beside the network, so a group of them
works there too.

Groups also lower the cost, which depends on the number of features and not
of columns. The gradient methods take the gradient of every column at once,
so a group's value is the sum of its columns' values, and the cost does not
change.

## One row

{func}`lazy.plotting.plot_row` (or `explanation.plot_row(row)`) draws one
explained row's attributions as a card. Its top panel sums the row's
attributions over each group of source columns, by default each modality
of the columns' encoders, the largest group on top: a solid bar for the sum
of the positive attributions, a hatched bar for the sum of the negative
ones, and a tick at their net sum. Below it, a panel per group draws the item
of each column in the group. An image renders under a heat map of its pixel
attributions summed into square patches of `patch` pixels. A spectrum or time
series renders as a line coloured point by point. Text renders as tokenizer
pieces in shaded boxes, and tabular columns render as bars.
A gradient method gives values below the column in `item_values`, and
`expand` gives them for any method; a column without them draws its item
alone. The text panel needs `model`, whose encoder splits the text into
the pieces of its attributions; the prefix and the special tokens get none
and are left out:

```python
explanation = interp.explain(
    model, X_test, y_test, X_train, y_train, method="gradient"
)
drawn = explanation.plot_row(12, X=X_test, model=model)
drawn.summary  # each group's positive, negative, net and absolute sums
```

`explain` records each column's modality in `explanation.modalities` and the
rows' targets in `explanation.y`, which the card's title gives. `groups`
takes `{group: source columns}` in place of the modalities.

## Density build-up

{func}`lazy.interp.buildup` shows how one row's predicted distribution
changes as the features are added one at a time. Step $k$ predicts from the
first $k$ features of an order, $S_k$, removed and refitted as in Shapley
values, with the same `at`, `expand`, `groups` and `exact`. Step 0 has no
feature and gives the model's marginal estimate, $v(\emptyset)$, and the
last step gives $v(F)$. The change at step $k$ is
$v(S_k) - v(S_{k-1})$, the marginal contribution of the features it adds
given those before it. It depends on the order, so it is not an
attribution. By default the order ranks the features as the bar plot
does: by the absolute value of the mean of their leave-one-covariate-out
values over the rows of `X`. `order="row"` ranks them by the row's own
values, and a list of names, or an `explanation`, sets the order. `max_features=k`
adds the first $k$ features alone and the rest together in one step:

```python
built = interp.buildup(
    model, X_test, y_test, X_train, y_train, row=0, max_features=5
)
built.plot()  # Ridges from no features (top) to all; changes per metric.
```

`built.plot()` ({func}`lazy.plotting.plot_buildup`) draws the steps'
densities as ridges, from no feature at the top to all, beside a panel per
metric of each step's change. It costs one fit and one prediction of the row
per step. The default order
costs leave-one-covariate-out over every row of `X` besides, one fit per
feature plus one; `order="row"` explains the row alone, and an `explanation`
that is already computed costs nothing.

## Context rows

A model's prediction depends on its context as much as on the features of the
row. {func}`lazy.interp.explain_context` attributes the same metrics to the
rows of the context, with the same `metric` and the same signs: a positive
value of a score means that the context row improves the prediction.

```python
explanation = interp.explain_context(model, X_test, y_test, X_train, y_train)
explanation.top(5)         # each row's 5 most influential context rows
```

`explanation.values` has one value per metric, explained row and context
row, and `explanation.context_rows` gives the positions of those context rows
in `X_context`. `explanation.top(k)` lists, for each explained row, the $k$
context rows with the largest absolute values; `sign="positive"` keeps only
the positive values, from the largest, and `sign="negative"` only the
negative ones, from the most negative. `explanation.top(k, X_context=X_train)`
adds each context row's features.

Explain rows that are not in the context here too. A model recognizes its
context rows, so the prediction of a row of the context rests on its own copy
there.

### Gradient times input

`method="gradient"`, the default, gives context row $r$ the gradient of the
metric $s_i$ of row $i$ in the row's features, times their offsets from the
baseline $b$, summed over the features:

$$
\psi_{ir} = \sum_j \frac{\partial s_i}{\partial x^{\mathrm{c}}_{rj}}\,
\bigl(x^{\mathrm{c}}_{rj} - b_j\bigr),
$$

where $x^{\mathrm{c}}_{rj}$ is feature $j$ of context row $r$, and $b$ is the
mean of `X_context` by default or the row that `baseline` gives. A missing
value of a context row gets 0, as in the gradients of `explain`. It measures
what moving the context row from the baseline to where it is does to the
prediction, to first order. It does not see the row's target, so a row whose
target is wrong but whose features are typical can get a small value.

Every metric of a row depends on the whole context, so each takes a
backward pass of its own: the cost is one forward pass per 64 rows and one
backward pass per metric and row, each about as costly as a forward pass. The model must
be fitted on `X_context` and `y_context` with a differentiable forward pass,
as for the gradient methods of `explain`.

On a pipeline, the gradient is taken in the columns that the gradient reaches,
as above, except that it stops at the outputs of a Tabularizer's encoders:
going through an encoder would encode the whole context on the autograd graph
for every batch. `through_encoders=True` asks for it, and `at` names a stage.

### Leave one out

`method="loo"` refits the model without each context row:

$$
\psi_{ir} = s_i(C) - s_i(C \setminus \{r\}),
$$

where $C$ is the whole context. It works on any model, sees the targets, and
costs one fit per context row, plus one. `rows` limits it to some context rows:
a number of them, drawn with `random_state`, or their positions. A model that
bags its context rows (`bag_size`) draws other bags without $r$, so its values
hold that redraw as well as $r$'s own effect; fit it without bagging to
measure $r$ alone.

On a fitted {class}`~lazy.pipeline.LazyPipeline`, by default
(`exact=False`), the fitted steps stay as they are: the context and the rows go through them once,
and each fit is a clone of the model at the end, on the steps' output without
$r$. For an in-context model a fit only stores the context, so the cost is
one pass through the steps and $n+1$ predictions. The pipeline must have
been fitted on `X_context`, and the values leave out how the steps, such as a
scaler or a reducer, depend on $r$. Unlike a feature left out, a row left out
leaves every column, so a step that mixes columns can stay as fitted too.
`exact=True` refits the whole pipeline without each row, as an unfitted
pipeline, a stage other than the input, or an ensemble of pipelines with
steps does. `explanation.exact` records which ran; a model with no steps
refits either way and records `True`.

### Plots of context rows

`explanation.importance()` and `explanation.plot()` read the context rows as
the features of [the plots above](#what-is-attributed), each named
`context <r> (y=<target>)`: a context row's importance is its mean influence
$\frac{1}{n}\sum_i \psi_{ir}$ over the explained rows. `kind`, `max_features`
(the most influential context rows), `highlight=` and
`uncertainty="bootstrap"`, over the explained rows, work as for features;
`uncertainty="method"` raises an error, since both methods keep no draws.
`explanation.as_explanation()` gives the {class}`~lazy.interp.Explanation`
they read, at the stage `"the context"` and the level `"context row"`.

`explanation.plot_density(i, model=model, X=X_test)`
({func}`lazy.plotting.plot_context_density`) draws explained row $i$'s
predicted density, on the grid that scored it (`explanation.grid`), with its
true target as a dashed line, and below it a tick
per context row at its target $y^{\mathrm{c}}_r$: in the upper lane the rows
with $\psi_{ir} > 0$, which help its score, in the lower lane those with
$\psi_{ir} < 0$. A tick's colour is $\psi_{ir}$ on a diverging map centred at
zero, blue for help, and its width grows with $|\psi_{ir}|$; a row of zero
influence is not drawn, and `max_context` keeps the most influential, 60 by
default (`None` for all). It shows whether the rows that help sit where the
density puts its mass.

`explanation.plot_neighbors(i, X=X_test, X_context=X_train)`
({func}`lazy.plotting.plot_neighbors`) shows the rows themselves: explained
row $i$, then the `max_neighbors` context rows of largest $\psi_{ir} > 0$
and of most negative $\psi_{ir}$, as strips of
{func}`lazy.plotting.plot_rows`. Each strip holds the row's target (a context
row's followed by its difference from row $i$'s), its influence as a small
bar on one scale, and one cell per column: an image as a thumbnail, a series
as a sparkline, a text, and a tabular value: bold where it equals row $i$'s,
in dark ink where a number is within 5% of its column's interquartile range,
over the rows drawn, of row $i$'s, and grey otherwise. A long column name
wraps at an underscore onto two lines. The columns of items are those that
`explain_context` read from the model's encoders (`explanation.modalities`).
With `explanation=` from {func}`lazy.interp.explain` of the same rows, the
tabular columns are row $i$'s 4 of largest $|\phi_{ij}|$.

The three plots say "influence" for $\psi_{ir}$, and those of an ensemble
name its number of members in their titles (`explanation.n_members`), as the
plots of {func}`lazy.interp.explain` do.

The plots of one row hatch its negative values: the row card's summary and
its tabular panel, and the neighbours' influence, where what helps and what
hurts the row are read side by side. The plots of the population, which
average over the rows, draw negative bars solid, and the bar's direction
shows the sign.
