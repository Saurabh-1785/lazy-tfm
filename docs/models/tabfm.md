# TabFM

TabFM, from Google Research, is a tabular foundation model pretrained on
synthetic tables generated from structural causal models. It alternates
attention across the columns and the rows of the table, compresses each row
into a single vector, and then passes the rows to a large transformer that
does in-context learning. TabFM's own regressor predicts a single value per
row, so LAZY instead builds the distribution from TabFM's classifier, which
predicts at most ten classes: a classifier first predicts which of
`n_coarse_bins` equal-mass bins of the target a row falls in, and one
classifier per coarse bin then predicts which of `n_fine_bins` sub-bins.
This gives a histogram over at most 100 bins, which is 10 by 10 for a context
of 500 rows or more. TabFM v1.0, the default, is the largest model in LAZY
and needs a GPU to be practical. TabFM v1.1 has the same architecture at half
the embedding width (128 rather than 256): 410 million parameters rather than
1.64 billion, stored in bfloat16. LAZY runs both with the same settings.

```python
model = lazy.LazyModel("tabfm")                  # v1.0
model = lazy.LazyModel("tabfm", version="v1.1")  # the smaller v1.1
```

**Paper:** [Kong et al. 2026](https://arxiv.org/abs/2609.37959). **Code:**
[google-research/tabfm](https://github.com/google-research/tabfm). **Blog
post:** [Introducing
TabFM](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/).
**Weights:** [google/tabfm-1.0.0-pytorch](https://huggingface.co/google/tabfm-1.0.0-pytorch)
and [google/tabfm-1.1.0-pytorch](https://huggingface.co/google/tabfm-1.1.0-pytorch)
on Hugging Face, under the TabFM Non-Commercial License v1.0. For more than
a few thousand query rows, run `lazy setup` to install TabFM's repository
build (see {doc}`../installation`).

## Classification

`LazyModel("tabfm")` classifies directly through upstream's `TabFMClassifier`
head on the same `classification` checkpoint already pinned for regression, so no
second checkpoint downloads (`v1.0` and `v1.1`). Both versions natively classify
up to 10 classes (targets with more raise `ValueError` before any weights load).
Members share upstream's `class_shift=True` cyclic shifts (`class_shuffle=False`
turns them off), average logits across members, and divide by
`softmax_temperature` (0.9 by default) before the softmax. With `kv_cache=True`
(the default), TabFM streams through LAZY's classification KV cache instead of
recomputing context attention on every batch.

## Defaults

The table lists the creators' defaults in their `TabFMClassifier`, the part of
TabFM that LAZY uses, next to LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Output for regression | one value per row, from the regression checkpoint | a histogram from the classification checkpoint (`n_coarse_bins="auto"`, `n_fine_bins="auto"`) |
| Ensemble members | 32 | `n_estimators=8` |
| Feature preprocessing | none and a power transform, alternating | the same (`transforms="auto"`) |
| Feature shuffling | random permutations, with the class labels shifted | the same (`feature_shuffle=True`) |
| Softmax temperature | 0.9, after averaging the members' logits | the same (`softmax_temperature="auto"`) |
| Outlier clipping | soft clip at 4 standard deviations | the same (`outlier_threshold="auto"`) |
| Maximum features | 500 | 500 |
| Categorical columns | detected by data type and ordinal-encoded | off: every column is numeric, a categorical one as its codes |
| Key/value cache | off; the context is re-encoded for every batch | on, with LAZY's own cache (`kv_cache=True`) |
| Precision | bfloat16, on a GPU and on a CPU | bfloat16 on a CUDA GPU, float32 on a CPU or an Apple GPU |
| Random seed | 42 | `random_state=0` |
| Row subsampling | none | none (`bag_size=None`) |

## Built-in standardizations

Before the network, TabFM imputes missing numeric values with the column mean,
drops constant columns, z-scores every column on the context and clips it at
100 standard deviations, then applies each member's transform (none, or a power
transform) and soft-clips outliers at 4 standard deviations. Inside the
network, any remaining missing value is replaced by $-100$; there are no
missing-value indicators. Since LAZY uses the classifier, the target is never
standardized: it is only binned, into equal-mass bins of the context targets
or, on request, the bins of `y_grid` (below), and a target outside the bins is
clipped to them with a warning.

## Where LAZY differs

The largest difference is that LAZY does not use TabFM's regression output,
since a single value per row has no distribution to keep. The two-level
hierarchy of classifiers is LAZY's own construction, and its resolution is set
by `n_coarse_bins` and `n_fine_bins`; `n_dither` adds copies of the hierarchy
on shifted bin edges, which smooths the histogram at a proportional cost.
Within each classifier, the settings that affect a prediction are the
creators', except that we run 8 members rather than 32, as for every other model, and use the seed 0 rather than
42. We compute in float32 on a CPU, where
TabFM uses bfloat16 everywhere, and LAZY caches the context's keys and values
in its own implementation, which gives the same answers as re-encoding the
context up to rounding, in less time. On a GPU with 1 member, 10,000 DC1
context rows and 10,000 queries at the default `chunk_size` of 8,192, a
prediction after a warm-up took 30.1 s with `kv_cache=True` and 47.4 s with `kv_cache=False`,
a ratio of 1.6 (see [Measurement
setup](../guide/scaling.md#measurement-setup)). The ratio grows as
`chunk_size` shrinks against the context. Under an explicit `transforms`, LAZY turns off both the soft clip
and the 500-feature cap.

## The differentiable pass

TabFM has a differentiable forward pass under its own recipe
(`transforms="auto"`, the default), and under any explicit `transforms` of
its own `"none"` and `"power"`, at any `outlier_threshold`. So
`LazyModel("tabfm")` needs no change of recipe for the gradient methods of
{func}`lazy.interp.explain`, `explain_context` or the adaptive reducer.
Under a transform that LAZY applies itself, such as `"quantile"` or
`"robust"`, the pass takes only the context of the fit, since LAZY's fitted
transform would not follow a context that moves: `explain` works, and
`explain_context` and the adaptive reducer refuse the fit. For each classifier of the hierarchy, LAZY fits
upstream's classifier on the context it is given, for the columns it keeps,
its fitted preprocessing, its members' column orders (500 columns each, drawn
at random, above 500 columns) and their class shifts. It then computes each
member's features on the graph: the mean imputation, the standardization,
for a `"power"` member the Yeo-Johnson power and a second standardization,
and the two-pass soft clip. The pass takes the features' values from
upstream's own fit, so the network reads what `predict` hands it, bit for
bit, and their gradients from the same steps on the graph; a Yeo-Johnson
power has the gradient of its fit, from the implicit function theorem. On the
tested tables (ties, a constant column, missing values, outliers, two rows,
an offset of $10^6$, 520 columns), the steps on the graph give upstream's
values within $2\times 10^{-15}$, and within $1.4\times 10^{-10}$ for the
offset of $10^6$, where standardizing magnifies the rounding of the values;
and their derivative along a random direction matches that of upstream's
refit to $10^{-4}$. A missing value has a gradient of 0. The members
run through the backbone as the streamed `predict` runs them, and their
logits are averaged as it averages them: each member's float32 logits over
the member count, summed in double precision.

On a CPU the pass's mean equals that of `predict` to float64 rounding: with
the v1.0 checkpoint, 8 members and 100 context rows of 3 columns, they
differed by $6\times 10^{-16}$ of the targets' standard deviation, and by
$3\times 10^{-16}$ with a tenth of the values missing, whether the pass put
the context on the graph or read it from the cache. With `kv_cache=False`, `predict` runs upstream's
`predict_proba`, which averages the members in float32, so the two differ by
float32 rounding. The pass runs each batch of `member_batch_size` members
under a checkpoint: the backward pass runs it again rather than keep its
activations, so the memory does not grow in proportion to `n_estimators`:
in that setting, with 20 query rows, the pass and the backward pass of the
log-likelihood peaked 1.3 GiB above the loaded model with 1 member and
2.0 GiB with 8. Upstream's backbone chunks its stages by fixed sizes (4,096
rows, 16 columns and 8,192 tokens), never by the free memory, so a member
run again runs as it ran first.

## Choosing the bins

By default (`"auto"`), TabFM picks its bins from the size of the context. Each
level gets $\lfloor\sqrt{n/5}\rfloor$ bins, between 2 and 10, for a context of
$n$ rows, so that a final bin holds about five context rows, and every context
of 500 rows or more gets 10 by 10. With fewer rows per bin the histogram is
overconfident. On one split of `yacht` (277 context rows, split seed
299792458) with 4 members, for example (one GB10 GPU, LAZY commit 59b2f01), the 7 by 7 bins that `"auto"` picks lower the CRPS from 0.631 to 0.517
and the NLL from 1.28 to 0.50 relative to 10 by 10. An integer sets a level's bin count
explicitly, from 2 to 10, and always gives equal-mass bins.

The equal-mass bins are used whether or not a `y_grid` is passed to the
constructor. With `n_coarse_bins="grid"` and `n_fine_bins="grid"` (always the
two together), the bins of the constructor's `y_grid`, which must have at most
100 bins, become the classes instead: the fine classes are its bins, and the
coarse classes are the fewest consecutive runs of at most ten of them. The
density is then built on that grid and never rebinned onto it. However, a bin
with no context rows gets zero probability, since the classifier cannot
predict a class it has not seen, so a true value that falls in such a bin has
zero density. On the same split of `yacht`, whose targets crowd at the low end, a grid of 50
equal-width bins left 2 of the 31 test values in empty bins and gave a CRPS of
0.566 and an NLL of 2.66, against 0.517 and 0.50 for the default equal-mass
bins. We therefore recommend `"grid"` only for a grid whose every bin is well
populated by the context. It does not take `n_dither > 1`, since shifted
copies would not keep the edges of the grid. A grid passed to `predict_proba`
never changes the bins and only rebins the answer, and `provenance_["bins"]`
records which bins a fit used.

`n_dither=1` is the default. When accuracy matters, we recommend `n_dither=3`,
which lowered the NLL in 12 of 13 settings, at 1.8 to 2.8 times the cost of a
prediction. The settings were `yacht`, `energy` and `concrete` with 3 seeds
each, and DC1 at 1,000 and 10,000 context rows with 2,000 test rows and 1
seed, all with 4 members and a 1,000-bin grid, on one GB10 GPU at LAZY commit
59b2f01. The exception was `yacht` at 7 by 7 bins (NLL +0.02).
