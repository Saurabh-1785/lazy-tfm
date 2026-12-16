# Adaptive reducer

{class}`lazy.Tabularizer` reduces its sources, each embedding and the table, to
a few columns by a fixed method per source, by default principal component
analysis (PCA), fitted without the frozen model that reads the columns. An
*adaptive reducer* is a small network in its place, trained for the frozen
model's own loss. It reads every source at its full width and gives as many
columns as the default reduction does. It keeps its network only if the network
beats that default on held-out rows; otherwise the Tabularizer keeps the
default.

It trains weights, the network's and never the model's, so it is opt-in (see
{doc}`philosophy`): a Tabularizer reduces by PCA unless `reducer="mlp"` is
given. Whether a network beats the default on the benchmarks is an open
research question, [#331](https://github.com/biprateep/lazy-tfm/issues/331),
and the designs below have not been measured yet
([#678](https://github.com/biprateep/lazy-tfm/issues/678)).

```python
import lazy

model = lazy.make_pipeline(
    lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp"),
    lazy.LazyModel("tabpfn"),
)
model.fit(X_train, y_train)
model.predict_proba(X_test)
model[0].history_   # the training and validation loss at each step
model[0].kept_      # "network", or "default" if the network did not beat it
```

`reducer="mlp"` uses the default settings.
{class}`lazy.encoders.AdaptiveReducer` holds them, and is given as `reducer`
to change one: `reducer=AdaptiveReducer(architecture="joint", n_steps=500)`. A
search reaches them as `tabularizer__reducer__architecture`.

A scikit-learn step is fitted before the model and never sees it. So the
training is part of {meth}`LazyPipeline.fit <lazy.pipeline.LazyPipeline.fit>`:
it fits every step but the model, trains the reducer through the model, then
fits the later steps again and the model on the trained reducer's columns. If
the network is kept after a step of training, the model's context is every row
but the training queries, whose columns the network was fitted to (see
"Training" below); `model[0].context_rows_` holds the positions of the rows it
reads. A method of {func}`~lazy.interp.explain` that uses the fitted pipeline,
a gradient method or one with `exact=False`, takes those rows as its context;
one that refits the pipeline, `"shapley"` or `"loco"` by default, takes the
whole context, which its refit splits again. A Tabularizer fitted on its own,
outside a `LazyPipeline`, gives the default reduction.

## What the network reads

The trained reducer removes no information before its network sees it, and
choosing `reducer="mlp"` overrides no other setting: one it cannot honour, a
column of items passed whole, is refused, not changed. The settings of a {class}`~lazy.Source` (see {doc}`encoders`)
shape the default reduction, the floor that the network must beat, and so the
width of the network's output; they do not cut its input:

| Setting | Default reduction | Trained reducer |
|---|---|---|
| `method` | how the source is cut to its share | how the floor cuts it; the network reads the whole source |
| `columns`, a budget | the source's share | the floor's share, and so the network's number of columns for that source |
| `columns=None`, or `table="keep"` | passes whole, outside the budget | passes whole, beside the network; a table can, a column of items is refused |
| `weight` | its claim on the budget | its claim on the budget, and its factor in the network's input (0 read as 1) |

A table that the default selects from, with `table="corr"`, the default, for
example, is read by the network whole: the network reads every column of the
table, and gives in place of the $k$ columns that the floor keeps raw $k$
columns of its own. So it is when the floor keeps every column of the table,
as when the selection's share or a budget of its own covers them: only
`columns=None` passes a source beside the network. Nothing in the Tabularizer
selects columns before the network; to leave a column out, drop it from `X`.

```{figure} ../figures/figs/adaptive_reducer.svg
:class: lazy-figure
:alt: Two panels over the same four sources: two embeddings, a block of statistics and a table of 10 columns. In the first, each source is cut by its own method to its share, the table by a selection of 2 of its columns, and the parts are joined into 8 columns. In the second, a network reads all four sources whole and gives 8 columns, and the default of the first panel is kept instead unless the network beats it on held-out rows.
:width: 100%

**Figure 1.** The same sources under the default reduction (a) and the trained
reducer (b), with `n_columns=8` and the defaults otherwise: `table="corr"`, and
a block of statistics for the image column, cut by PCA. The default cuts each source by its method to its share: PCA keeps 3, 2 and 1
components of the two embeddings and the block of statistics, and `"corr"`
selects 2 of the table's 10 columns, raw. The network reads all 384, 768, 12
and 10 columns, and its output has the floor's width: 8 columns of its own
(grey). The default is fitted alongside, as the floor, and the Tabularizer
keeps it unless the network beats it on held-out rows. A source passed whole,
by `columns=None` or `table="keep"`, goes beside the network instead.
```

## The previous design

Until this release, `reducer="mlp"` started at the principal components and
learned a correction to them: $f = h + B \tanh(A x + a) + b$, where $h$ is the
components kept and the output layer starts at zero, so that step 0 was PCA.
On four tables of MulTaBench (amazon_bestseller, book_price, mango_mass and
chocolate_bar_ratings), with TabPFN v3.5 and TabICL v2, its CRPS was never
more than 0.7% below PCA's. With TabPFN it kept the PCA start in 3 of the 4
runs, and its fits took 38 to 161 s against PCA's 1.5 to 6.2 s, 12 to 71
times as long (from 38/3.2 to 106/1.5)
([#665](https://github.com/biprateep/lazy-tfm/issues/665)). That run used
lazy at commit c867928, with the training settings of that commit
(validation every 10 steps, `patience=10`), the pretrained encoders
(DINOv2-small with registers for images, E5-small-v2 for text),
`n_columns=120` with equal weights, fold 0, at most 5,000 training and 2,000
test rows, an NVIDIA RTX 5080, `OMP_NUM_THREADS=6`, torch 2.14.0, tabpfn
10.3.0 and tabicl 2.2.1; it is one seed, 42.

A Tabularizer pickled with that design loads and transforms as it did, with
its network. A refit, or a clone, trains the design below.

## The default it must beat

`reducer="mlp"` first fits the *default reduction*: each source cut by its own
method, as `reducer="pca"` cuts it with the same {class}`~lazy.Source`
settings (see {doc}`encoders`), with one difference: the sources that share the
budget are reduced even when their columns fit in `n_columns`, which
`reducer="pca"` would pass unchanged. Let $k$ be the number of the default's
columns within `n_columns`, and $k_s$ those of source $s$; the network gives
$k$ columns in their place. A {class}`~lazy.Source` with a method or a budget
of its own sets the default's cut of its source, and so the $k_s$ of the
`"separate"` design below. A column of items cannot pass unchanged beside the
network (`columns=None`). The table can, with `table="keep"` or
`table=lazy.Source(columns=None)`: it passes whole beside the network, and the
network reads the embeddings alone, in every design. A table that the default
passes whole only because a budget of its own, or the share of a selection
(`"corr"`, `"qr"` or `"leverage"`), covers its columns is a source of the
network as any other: the network reads it, and gives as many columns for it
as the default keeps.

The default that the Tabularizer keeps is fitted on every row of the context.
The default that the network is compared with is fitted again, on the rows
that are not validation queries (see "Training" below), so that a method that
reads the targets, `"pls"` or `"corr"`, reads none of theirs: the comparison is
out of sample for both. The later steps of the pipeline are fitted again on
its columns of those rows, and the model on its columns of the support rows and
a draw of the training queries (see "Training" below); the model then predicts the validation queries that decide whether the network
is kept as `predict` would, so a column
that the default selects raw reaches it as it is, a category too. This refit
costs one fit of the reduction, on fewer rows than the first, and one fit and
prediction of the model. If the default cannot be fitted again on those
rows, as when they hold a single item of a column that the context has two
of, `fit` warns and keeps the default untrained: `kept_` is `"default"`,
`default_loss_` is `NaN` and `history_` has no row.

## The networks

Let $z_s$ be the standardized columns of source $s$ in a row: an embedding, or
a column's block of statistics, as {doc}`encoders` standardizes it, a missing
item's columns set to 0, or the
row's columns of the table that `remainder` gives, standardized with the mean
and standard deviation of the context's finite values (`remainder_mean_` and
`remainder_scale_`), a missing or infinite value set to 0, the mean. Each
source is multiplied by its factor $w_s$ of `weights_`, as the default ranks it,
and all by one number $c$, so that the columns of

$$
x = c\,[w_1 z_1, \dots, w_S z_S]
$$

have a variance of 1 on average over the context. A source whose factor is 0
but to which the default still gives columns, as `weight=0` beside a shared
budget gives it the columns that no other source claims, has $w_s = 1$ here:
its weight sets its claim on the budget, and the network still reads it. Let
$m$ be the row's mask:
one entry per source of items, an embedding or a block of statistics, 1 if the
row has that source's item and 0 if it is missing. `AdaptiveReducer(architecture=...)` sets the design, each with
hidden layers of `hidden` units (32 by default):

- `"separate"` (the default): one network per source, of the source alone,
  which gives its $k_s$ columns in the default's order, so that each column
  reads one source:
  $g_s = B_s \tanh(A_s x_s + a_s) + b_s$. A missing item's own columns are
  `NaN` for the model, as the default's are. Its columns are named by their
  source, `notes__z0` for a column of items, `poster__statistics__z0` for a
  block of statistics and `table__z0` for the table.
- `"shared"`: an encoder per source, $h_s = \tanh(A_s x_s + a_s)$, 0 where the
  row lacks the item, whose codes and the mask feed one output layer:
  $g = B\,[h_1, \dots, h_S, m] + b$.
- `"joint"`: one network over every source and the mask:
  $g = B \tanh(A\,[x, m] + a) + b$.
- `"linear"`: one linear map, $g = W\,[x, m] + b$.

The columns of `"shared"`, `"joint"` and `"linear"` read every source, and are
named `embedding__z0` onwards. Which design, if any, should be the default is
what the pilot of [#678](https://github.com/biprateep/lazy-tfm/issues/678)
measures; `"separate"` is the default until then, as its columns keep the
default's division into sources, which {doc}`interpretability` reads.
`network_` holds the weights by name: `hidden_weight`, `hidden_bias`,
`output_weight` and `output_bias`, with the source's place in the names of
`"separate"` and `"shared"` (`hidden0_weight` for the first column of items;
the table's place follows them).

With `table="keep"`, which is `table=lazy.Source(columns=None)`, the table is
no source: the network reads the embeddings alone, and the model reads the
table's columns as they are, beside the network's, in training as at
prediction.

At step 0, each layer's weights are drawn from a normal distribution of
variance 1 over its number of inputs, from `random_state`; then each unit is
scaled and shifted so that its value before $\tanh$, or each output column,
has mean 0 and variance 1 over the context (over the rows that have the item,
for a source's own layers). No unit starts saturated, and every column starts
standardized. Weight decay, `weight_decay` (0.01 by default), shrinks each
weight at each step, as AdamW does: by `learning_rate * weight_decay` of
itself. These settings are a first choice, which the pilot will revisit.

`AdaptiveReducer(network=module)`, or a `torch.nn.Module` given as `reducer`,
trains that module instead, with no default to beat. It maps the standardized
sources without the factors, then the mask, $[z_1, \dots, z_S, m]$, of shape
(rows, $d + r + K$) for $d$ columns of the embeddings and blocks of
statistics, $r$ columns of the table and $K$ sources of items (an embedding or
a block of statistics, each), to every column it reduces to, at most `n_columns`,
named `embedding__z0` onwards, and it starts as it is given: step 0 is the
module itself. A copy of the module is trained, by Adam without weight decay
unless `weight_decay` is given, and the one given is left as it is. A
{class}`~lazy.Source` beside a module sets no method and no budget of its own.

## Training

`fit` splits the rows once, with `random_state`, into three parts apart: the
validation queries (`validation_fraction` of the rows), the training queries
(`query_fraction` of them) and the support rows (the rest). Training is
episodic, as a network is trained in mini-batches: each step draws its own
training queries $Q$ from the training queries (`query_size`, 256 by default)
and its support rows $S$ from the support rows (at most `support_size`, no cap
by default). A training query is never a support row. The network fits a
training query's columns to its target, so, were it also a support row, the
model would learn to trust such columns, which a new row's are not. The loss of
a step is the mean negative
log-likelihood (NLL) of its training queries under the model given its support
rows, both mapped by the network $g_\theta$:

$$
L_Q(\theta) = -\frac{1}{|Q|} \sum_{q \in Q}
\log p\bigl(y_q \mid g_\theta(x_q), \{(g_\theta(x_s), y_s)\}_{s \in S}\bigr),
$$

where $\theta$ is the network's weights and $p$ is the model's predicted
density.
That is the loss under `objective="nll"`. Under `objective="crps"`, $L_Q$ is
the mean continuous ranked probability score of the same densities on the
model's grid, as {func}`lazy.metrics.crps` gives it, in the target's units.
The default, `"auto"`, takes the CRPS for a model that predicts quantiles, such
as TabICL, and the NLL otherwise. A quantile model's density is 0 beyond one
quantile spacing past its outermost quantiles, so a query there has an infinite
NLL, and in an episode of a few hundred queries one usually is: no step would
update. The CRPS of such a query is finite. For classifiers, `objective`
accepts `"log_loss"`, `"brier"`, and ordinal `"rps"`, with `"auto"` resolving
to `"log_loss"`; splits and episodes are stratified by class while keeping at
least one support row per class, and validation and default comparisons score
the classifier's probabilities (including any `class_prior`).

The model is an ensemble of $n$ members, and its density combines theirs, as
`predict` combines them. Each step runs $k$ of them (`members_per_step`, 1 by
default), drawn anew at each step without replacement from the generator of
`random_state`, and $p$ in $L_Q$ is then the density of an ensemble of those
$k$ members alone, combined in the same way. With $k = 1$, a step lowers the
loss of one member's density, not of the ensemble's, so in expectation over
the draws it lowers the members' mean loss. For the NLL of an average of
probabilities, and the CRPS of an average of quantiles, the ensemble's loss is
at most the members' mean loss, by convexity. The memory and time of a step
grow with $k$, not with $n$. The validation loss, and so the best step and the
comparison with the default below, reads every member, as `predict` does.
`members_per_step=None` runs every member at each step.

Each step reads the network's support columns as constants, so the gradient
reaches $\theta$ through the queries' columns alone, and each step draws other
queries. The model reads its support once without autograd: every backend
encodes the support rows into a cache (upstream's cache of attention keys and
values for TabPFN, TabICL, Kumo and Causilo, upstream's prefill for TabFM,
and lazy's own for LimiX), then reads the queries against it, to float
rounding. The graph
of a step then holds its $|Q|$ queries, and the cache costs about what a
prediction on the same context does. With TabICL on 3,000 support rows of the
Letterboxd table, a reducer's training through every member peaks at 2.0 GiB
of GPU memory, against 10.8 GiB when the support is on the graph. `kv_cache=False` turns the cache
off.

Each size is capped by its part's rows, and `None` sets no other cap. Under the
NLL, a step's training queries are, where any are, rows whose target is
inside the buckets of the model fitted for the training, at most as many as
there are. A step whose
loss is still infinite, since each support moves the buckets a little, makes no
update. Under the CRPS, every row's loss is finite, and no row is preferred.
The gradient of $L_Q$ passes through the forward of each step between the
Tabularizer and the model, and through the model's differentiable forward
pass, which {doc}`interpretability` also uses, to $\theta$ alone. Each of the
`n_steps` steps of Adam, at `learning_rate`, updates $\theta$; of AdamW when
the weight decay is not 0.

So that the network learns to map a row that lacks an item, each step treats
each item of each row as missing with the probability `block_dropout` (0.1 by
default), its embedding and its block of statistics together, as an item that
a row lacks has neither; a row that would lose every item it has loses none,
so a table of one column of items drops nothing. A missing or
dropped item's own columns are `NaN` during training, as at prediction, for a
model whose differentiable pass reads a missing value as its `predict` does
(TabPFN, TabICL, TabFM, LimiX and Kumo). For another model they are 0 during
training, their mean, and `NaN` at prediction. The validation loss drops
nothing. It reads one draw of $|S|$ support rows, the same at each validation,
on which the model is fitted for the training.

The validation queries are split in two halves: $V_1$, which chooses the
network's best step, and $V_2$, which decides whether the network beats the
default. So a context needs at least 4 validation queries, 2 in $V_2$, for
`"mlp"`, and `fit` refuses a smaller one; a module, which has no floor, needs
1. The best step is the lowest of many validations on $V_1$, so its loss
there is lower than on new rows; on $V_2$, which chose nothing, it is not.

Validation runs at each step from 0 through `validate_first` (20 by default),
then at each multiple of `validate_every` (10 by default), and at the last
step. The network's best step is the validated step with the lowest
validation loss $L_V(\theta_t)$ on $V_1$, step 0 included. Training stops
early after `patience` validations in a row (3 by default) without a lower
$L_V$ than the best so far, but not before step `validate_first`, so `n_steps` is a cap. With
the defaults, a training whose $L_V$ never falls below step 0's stops at step
20, and a training whose $L_V$ is lowest at one of its first 20 steps has that
step as its best. If the best step is the last of `n_steps`, $L_V$ was still
falling, and `fit` warns that the training may not have converged.

The default reduction's loss on $V_2$, $L_V^0$, is the floor. The network's
model reads the support rows $S$, and the default's $S$ and a draw of
$\mathrm{round}(|S|\,m / (n - m))$ of the $m$ training queries, all mapped by
the default fitted again without the validation queries. Deployed, a kept
default's model reads all $n$ rows and a kept network's all but the training
queries, so the default's context is $n / (n - m)$ times the network's, 1.25 with the
defaults; the draw keeps that ratio when `support_size` caps $S$ far below the
other rows, where every training query would give the default several times
the network's context. The draw has a generator of its own, spawned from
`random_state`, so it leaves the training's draws as they are. It is the loss of the model's predicted
distributions, the NLL or the CRPS on the model's grid, as for the network;
the model's differentiable pass gives the network's densities, and `predict`
the default's. The pass is told that its context moves, and fits again on
the network's columns of the context the steps of the model's package that a
fit fits on its context, such as the powers of TabICL's `"power"` members or
Causilo's order of the columns. What is checked is that, for each of lazy's
backends, the pass on a context moved nonlinearly gives the means of
`predict` of the model fitted on that context, to 1e-5 of the targets'
standard deviation (`lazy.testing`'s
`the_gradient_pass_follows_a_context_that_moves`), and that the network's best
loss is what `predict` scores on its columns, to a relative 1e-6 for TabICL's
fake and Causilo's two versions on a random network, and to 1e-5 on TabICL's
checkpoint. For Causilo 1.5 that is on the columns that the pass read, which
`transform` gives to 1e-12: Causilo 1.5 orders the columns by the bytes of
their first values, so a change in the last bit of one can reorder them and
move the prediction by far more. A backend whose pass cannot be told that its context moves is
refused. Let $d_v$ be the network's loss of validation query $v \in V_2$, at
its best step, less the default's. The Tabularizer keeps the network if

$$
\bar d + \frac{s_d}{\sqrt{|V_2|}} < 0,
$$

where $\bar d$ is the mean of the $d_v$ and $s_d$ their standard deviation:
the network must be better by more than one standard error of the difference.
If a loss is infinite, the network is kept if its mean loss is lower.
Otherwise the default is kept, so with `reducer="mlp"` the reducer is
never worse than the default on $V_2$, up to that margin. `history_` holds
$L_Q$ at each step run and $L_V$ on $V_1$ where it ran (`NaN` elsewhere), in
the columns `train_nll` and `validation_nll`, or `train_crps` and
`validation_crps`; `best_step_` the network's best step; `kept_` whether the
Tabularizer kept the network (`"network"`) or the default (`"default"`);
`default_loss_` $L_V^0$, on $V_2$; and `context_rows_` the rows of the
model's context. `LazyPipeline.provenance_` records `kept_` under
`"trained"`, by the step's name. A module has no floor: its best step is
kept, step 0 is the module as given, and all of $V$ chooses its step.

A kept network's model reads, as its context, the support rows and the
validation queries, whose columns the network was never fitted to, and not the
training queries; a kept default's reads every row, as does a network kept at
step 0, which read no target. With the defaults, a trained network's model
reads 80% of the rows. A pipeline fitted before `context_rows_` existed has
none, and its model read every row.

## Cost and limits

- Each step runs the model's forward pass on its training queries, with their
  autograd graph, against the support rows, which TabPFN encodes once without
  one; a validated step also runs it on the validation queries, without a
  graph. With the previous design, TabPFN v3.5-fast on 10,000 rows, 120
  columns and 2 members in float32, every member run at each step, the
  training peaked at 9.3 GB on an
  NVIDIA RTX 5080, about the 9.1 GB of fitting and predicting on the same
  rows, at about 7 s a step.
  Another backend holds the graph of the support rows too, which grows with
  them, the columns and the step's members; lower `support_size` then, as one
  lowers a batch size. The graph of a step holds the activations of its
  `members_per_step` members; a validated step runs every member, without a
  graph. `fit` also fits the model twice: on
  the support rows, for the forward pass, mapped by the network at step 0
  (by the module as given, for a module), and on the context rows, mapped
  by the reduction kept. For `"mlp"`, it fits the default again, the later
  steps and the model once more, and predicts the validation queries of
  $V_2$, for the default's loss. Given parameters, as metadata routing passes them, it
  also fits the model with them on the whole context before the training.
- The items are encoded once, and the network trains on their embeddings, in
  float64 on the CPU. The model's pass runs on the model's device.
- The model needs a differentiable forward pass, and every step between the
  Tabularizer and the model a forward ({doc}`interpretability` lists them).
  The model must also apply no transform or clip fitted on the context, such
  as `"quantile"`: its fitted parameters would not follow the columns that the
  network changes at each step. `transforms=("none",)` and
  `outlier_threshold=None` qualify, and so do TabPFN v3.5's default recipe
  and TabICL's: their passes compute the fingerprint, the soft clip's bounds
  and TabICL's Yeo-Johnson powers from the mapped context at each step, as
  `predict` would, with the gradient of the powers' fit.
- The network reads the table as the default does: its numeric columns, and
  each other column through `categorical_encoder`, a one-hot encoding by
  default. A missing or infinite value is read as its column's mean, and an
  item may be missing. A column that the default selects raw, a category
  too, reaches the model only in the default's score, which runs `predict`.
  A table that passes whole beside the network, by `columns=None`, reaches the
  model's differentiable pass as it is, so its columns must be numeric and
  finite, but for a missing value where the model's pass reads one; `fit`
  refuses another.
- Under the NLL, a query whose target falls outside the model's buckets has an
  infinite NLL. A step whose validation loss is infinite is never kept.
- The model's own limits hold for the new columns too. TabPFN, for example,
  refuses a differentiable pass over more columns than it reads per member.
- TabPFN v3.5 also reads each value's rank among the support rows' values of
  its column, whose gradient is zero ({doc}`interpretability`, "Models that
  rank their inputs"). Training runs on the exact ranks, so the network
  learns only through the values themselves, not through their ranks.
- Parameters given to `fit` for a step reach the first fit of each step only.
