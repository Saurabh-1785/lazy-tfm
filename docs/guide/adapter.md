# Adaptive reducer

{class}`lazy.Tabularizer` reduces its embeddings to a few columns by principal
component analysis (PCA), which is fitted without the target. An *adaptive
reducer* is a small network in its place, trained for the frozen model's own
likelihood: it starts at the principal components and learns which directions
of the embeddings the model needs.

It trains weights, the network's and never the model's, so it is opt-in (see
{doc}`philosophy`): a Tabularizer reduces by PCA unless `reducer="mlp"` is
given. Whether it beats PCA on the benchmarks is an open research question,
[#331](https://github.com/biprateep/lazy-tfm/issues/331). On four tables of
MulTaBench (amazon_bestseller, book_price, mango_mass and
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

```python
import lazy

model = lazy.make_pipeline(
    lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp"),
    lazy.LazyModel("tabpfn"),
)
model.fit(X_train, y_train)
model.predict_proba(X_test)
model[0].history_   # the training and validation loss at each step
```

`reducer="mlp"` uses the default settings.
{class}`lazy.encoders.AdaptiveReducer` holds them, and is given as `reducer`
to change one: `reducer=AdaptiveReducer(n_steps=500)`. A search reaches them
as `tabularizer__reducer__n_steps`.

A scikit-learn step is fitted before the model and never sees it. So the
training is part of {meth}`LazyPipeline.fit <lazy.pipeline.LazyPipeline.fit>`:
it fits every step but the model, trains the reducer through the model, then
fits the later steps again and the model on the trained reducer's columns. A
Tabularizer fitted on its own, outside a `LazyPipeline`, keeps the network as
it starts, which is PCA.

## The network

Let $z$ be the standardized embeddings of a row, side by side, and $t$ the
row's columns of the table, those that `remainder` gives, standardized with
the mean and standard deviation of the context's finite values
(`remainder_mean_` and `remainder_scale_`), a missing or infinite value set
to 0, the mean. Let $h = W [z, t] - c$ be the $k$ components that the Tabularizer keeps
(`n_columns`), of the embeddings and of the table, as {doc}`encoders` defines
them. Let $m$ be the row's mask: one entry per column of items, 1 if the row
has that item and 0 if it is missing. The network reads $x = [z, t, m]$ and
gives every column the model reads, $k$ in all:

$$
f(z, t, m) = h + B \tanh\bigl(A\,x + a\bigr) + b,
$$

where $A$, $a$, $B$ and $b$ are the weights of a multilayer perceptron (MLP)
with one hidden layer of `hidden` units, added to $h$ as a residual. The
columns keep the names of the components, with `z` in place of `pc`:
`notes__z0` for a column of items, `table__z0` for the table.

With `table="keep"`, or `n_columns={"table": None, "total": k}`, the table is
no source: the network reads $x = [z, m]$, and the model reads the table's
columns as they are, beside the network's, in training as at prediction.

Each row of $W$ is zero outside one source, an embedding or the table, at
step 0 and through training. Where a row's item is missing, its entries of
$z$ and $h$ are 0 inside the network, the mask says so, and its own
components are `NaN` for the model, as without a network.

At step 0, $W$ holds the principal components kept, and $B$ and $b$ are zero,
so that $f = h$: PCA. $A$ and $a$ are drawn uniformly within
$1 / \sqrt{d + r + K}$ of zero, for $d$ embedding columns, $r$ columns of the
table ($r = 0$ with `table="keep"`) and $K$ columns of items. The standardizations stay as fitted.

`AdaptiveReducer(network=module)`, or a `torch.nn.Module` given as `reducer`,
trains that module in place of the network above. It maps $x$, of shape
(rows, $d + r + K$), to every column it reduces to, at most `n_columns`,
named `embedding__z0` onwards, and it starts as it is given. A copy of the module is trained, and
the one given is left as it is.

## Training

`fit` sets aside the validation queries $V$ (`validation_fraction` of the
rows), with `random_state`. Training is episodic, as a network is trained in
mini-batches: each step draws its own training queries $Q$ (`query_size`, 256
by default), and its support rows $S$ are the other rows (at most
`support_size`, no cap by default). The loss of a step is the mean negative
log-likelihood (NLL) of its training queries under the model given its support
rows, both mapped by the network:

$$
L_Q(\theta) = -\frac{1}{|Q|} \sum_{q \in Q}
\log p\bigl(y_q \mid f_\theta(z_q), \{(f_\theta(z_s), y_s)\}_{s \in S}\bigr),
$$

where $\theta = (W, A, a, B, b)$ and $p$ is the model's predicted density.
That is the loss under `objective="nll"`. Under `objective="crps"`, $L_Q$ is
the mean continuous ranked probability score of the same densities on the
model's grid, as {func}`lazy.metrics.crps` gives it, in the target's units.
The default, `"auto"`, takes the CRPS for a model that predicts quantiles, such
as TabICL, and the NLL otherwise. A quantile model's density is 0 beyond one
quantile spacing past its outermost quantiles, so a query there has an infinite
NLL, and in an episode of a few hundred queries one usually is: no step would
update. The CRPS of such a query is finite.
Each step reads the network's support columns as constants, so the gradient
reaches $\theta$ through the queries' columns alone, and each step draws other
queries. The model reads its support once without autograd: every backend
encodes the support rows into a cache (upstream's cache of attention keys and
values for TabPFN, TabICL, Kumo and Causilo, upstream's prefill for TabFM,
and lazy's own for LimiX), then reads the queries against it, to float
rounding. The graph
of a step then holds its $|Q|$ queries, and the cache costs about what a
prediction on the same context does. With TabICL on 3,000 support rows of the
Letterboxd table, a reducer's training peaks at 2.0 GiB of GPU memory, against
10.8 GiB when the support is on the graph. `kv_cache=False` turns the cache
off.

Each size is capped by the rows: $|Q|$ by `query_fraction` of them, and $|S|$
by the rest of those that are not validation queries; `None` sets no other
cap. Under the NLL, the training queries are, where enough are, rows whose
target is inside the buckets of the model fitted for the training. A step whose
loss is still infinite, since each support moves the buckets a little, makes no
update. Under the CRPS, every row's loss is finite, and no row is preferred.
The gradient of $L_Q$ passes through the forward of each step between the
Tabularizer and the model, and through the model's differentiable forward
pass, which {doc}`interpretability` also uses, to $\theta$ alone. Each of the
`n_steps` steps of Adam, at `learning_rate`, updates $\theta$.

So that the network learns to map a row that lacks an item, each step treats
each item of each row as missing with the probability `block_dropout` (0.1 by
default); a row that would lose every item it has loses none. A missing or
dropped item's own columns are `NaN` during training, as at prediction, for a
model whose differentiable pass reads a missing value as its `predict` does
(TabPFN, TabICL, TabFM, LimiX and Kumo). For another model they are 0 during
training, their mean, and `NaN` at prediction. The validation loss drops
nothing. It reads one support of $|S|$ rows, the first episode's, on which the
model is fitted for the training.

Validation runs at each step from 0 through `validate_first` (20 by default),
then at each multiple of `validate_every` (10 by default), and at the last
step. The reducer keeps the validated step with the lowest validation loss
$L_V(\theta_t)$. Step 0 is a candidate, so the reducer falls back to PCA when
training does not help. Training stops early after `patience` validations in a
row (3 by default) without a lower $L_V$, but not before step `validate_first`,
so `n_steps` is a cap. With the defaults, a training whose $L_V$ never falls
below step 0's stops at step 20 and keeps step 0, and a training whose $L_V$ is
lowest at one of its first 20 steps keeps that step. If the
kept step is the last of `n_steps`, $L_V$ was still falling, and `fit` warns
that the training may not have converged. `history_` holds $L_Q$ at each step
run and $L_V$ where it ran (`NaN` elsewhere), in the columns `train_nll` and
`validation_nll`, or `train_crps` and `validation_crps`, and `best_step_` the
step kept.

## Cost and limits

- Each step runs the model's forward pass on its training queries, with their
  autograd graph, against the support rows, which TabPFN encodes once without
  one; a validated step also runs it on the validation queries, without a
  graph. With TabPFN v3.5-fast on 10,000 rows, 120 columns and 2 members in
  float32, the training peaked at 9.3 GB on an NVIDIA RTX 5080, about the
  9.1 GB of fitting and predicting on the same rows, at about 7 s a step.
  Another backend holds the graph of the support rows too, which grows with
  them, the columns and the members; lower `support_size` then, as one lowers
  a batch size. `fit` also fits the model twice: on
  the support rows, for the forward pass, and on the whole context, mapped by
  the kept network. Given parameters, as metadata routing passes them, it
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
- The columns of the table must be numeric. A missing or infinite value is
  read as its column's mean, and an item may be missing. When the table
  passes unchanged, the model reads the table's values as they are, so they
  must be finite, but for a missing value where the model's differentiable
  pass reads one.
- Under the NLL, a query whose target falls outside the model's buckets has an
  infinite NLL. A step whose validation loss is infinite is never kept.
- The model's own limits hold for the new columns too. TabPFN, for example,
  refuses a differentiable pass over more columns than it reads per member.
- TabPFN v3.5 also reads each value's rank among the support rows' values of
  its column, whose gradient is zero ({doc}`interpretability`, "Models that
  rank their inputs"). Training runs on the exact ranks, so the network
  learns only through the values themselves, not through their ranks.
- Parameters given to `fit` for a step reach the first fit of each step only.
