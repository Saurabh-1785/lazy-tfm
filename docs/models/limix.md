# LimiX-2

LimiX-2, from Stable AI, is a large structured-data model pretrained on
synthetic data from structural causal models with a context-conditional
masked-modeling objective, which it uses to approximate the joint distribution
of the features and the target given the context. A single
pretrained model performs classification, regression and missing-value
imputation. For regression it predicts the probability of each of 5,000
buckets of the standardized target, which LAZY keeps as the model's native
distribution. With 406 million parameters it is the second-largest model in
LAZY, and it needs a GPU.

```python
model = lazy.LazyModel("limix")
```

**Papers:** LimiX ([LimiX team 2025](https://arxiv.org/abs/2509.03505)) and
LimiX-2 ([Zhang et al. 2026](https://arxiv.org/abs/2609.17488)). **Code:**
[limix-ldm-ai/LimiX](https://github.com/limix-ldm-ai/LimiX), which LAZY
downloads (see {doc}`../installation`). **Project page:**
[limix.ai](https://www.limix.ai/). **Weights:** [stable-ai/LimiX-2 on Hugging
Face](https://huggingface.co/stable-ai/LimiX-2), under the StableAI LimiX
Non-Commercial License, which also requires the attribution "Built with
StableAI LimiX".

## Classification

`LazyModel("limix")` classifies using the same `LimiX-2.ckpt` weights as regression
through LimiX-2's 10-class head (`task_type="Classification"`). Targets with
more than 10 classes raise `ValueError` before any weights load. Matches upstream
`LimiXPredictor`'s context-fitted `MinMaxScaler` on finite feature columns and
balanced class permutations (`class_shuffle=True` by default, or identity order
when `False`), while reusing LAZY's 8-member preprocessing block
(`auto_quantile` and `auto_power`) rather than upstream's 32-member
`cls_default_noretrieval_v2*.json` configurations. Member logits are divided by
`softmax_temperature` (0.9 by default), unpermuted, softmaxed per member, and
averaged across the ensemble. `kv_cache=True` caches the context's
sample-attention inputs just as it does for regression.

## Defaults

The table lists the creators' defaults in their `LimiXPredictor` and the
regression configuration shipped with LimiX, next to LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Output for regression | the mean of the predicted distribution | the full 5,000-bucket distribution |
| Ensemble members | 32, fixed by the configuration | `n_estimators=8`; any number in blocks of the same recipe |
| Feature preprocessing | 32 pipelines that mix power, quantile and KDI transforms, SVD components, polynomial interactions and a row fingerprint | LimiX-2's first recipe, which LimiX keeps as `reg_default_noretrieval_v2_lagacy.json`: 4 members with a quantile transform plus the original features and an SVD, 4 with a power transform (`transforms="auto"`) |
| Feature shuffling | a shuffle, a rotation or none, by member | a shuffle (`feature_shuffle=True`) |
| Softmax temperature | 0.9, then the members' probabilities averaged | the same (`softmax_temperature="auto"`) |
| Outlier clipping | none | none (`outlier_threshold="auto"`) |
| Categorical columns | detected (fewer than 4 distinct values in at least 100 rows) and encoded | off: every column is numeric |
| Preprocessing fitted on | the context only | the context only |
| Key/value cache | none | on, ported from LimiX (`kv_cache=True`) |
| Precision | float16 autocast on a GPU, float32 on a CPU | float16 autocast on a CUDA GPU, float32 on a CPU or an Apple GPU (`mixed_precision=True`) |
| Random seed | 0 | `random_state=0` |
| Row subsampling | none | none (`bag_size=None`) |

## Built-in standardizations

LimiX-2 z-scores the target with the mean and the sample standard deviation of
the context (a bag whose targets are all equal is left unscaled), and its
buckets are fixed in that standardized space. Before the network, each member drops constant and
empty columns and applies its transform: a quantile transform with one
quantile per five rows, kept beside the original features and followed by a
singular value decomposition, or a power transform followed by
standardization. Inside the network, missing and infinite values are replaced
by the context mean and flagged with indicators, every feature is z-scored on
the context and clipped at 100 standard deviations, and the features are
rescaled by the fraction that are valid. LAZY keeps all of these.

## Where LAZY differs

LAZY keeps the distribution that LimiX-2 predicts, while LimiX's own `predict`
reduces it to its mean. We treat every column as numeric, and we run
LimiX-2's first eight-member recipe, not the 32-member recipe that LimiX has
shipped as its default since November 2026. The member recipe, the
transforms, the column permutations and their seeds are LimiX's. However,
the random feature embeddings inside the network are drawn from a separate
CPU generator per member rather than from PyTorch's global one, so LAZY's
answers agree with LimiX's only within the variation between random seeds,
not bit for bit. They are drawn on the CPU and moved to the GPU, so a GPU
starts from the same draw as a CPU. LAZY also adds a key/value cache, which
upstream LimiX lacks, and lets `n_estimators` take any value by repeating the
eight-member recipe. LimiX states no maximum context size, but on DC1
photometry its accuracy degrades above about 20,000 context rows. On all
390,990 test rows of the representative DC1 set, on a 200-bin grid, its CDE
loss was −14.15 at 20,000 context rows, −13.98 at 30,000 and −13.60 at
43,486, while 32 bags of 20,000 rows gave −14.375 at 43,486 (one GB10 GPU,
LAZY commit 0774d1d, LimiX-2 weights de07b67). LAZY therefore warns above that
size; bagging (e.g., `bag_size=20_000`, so that each member sees at most
20,000 rows) keeps every member within that size.

LimiX-2's own recipe (`transforms="auto"`, the default) has a differentiable
pass, so `LazyModel("limix")` needs no change of recipe for the gradient
methods of {func}`lazy.interp.explain`, `explain_context` or the adaptive
reducer. The pass fits each member's pipeline again on the context it is
given, as at fit, and takes the member's views of the context and the
queries from it, so that their values are those that `predict` reads, bit
for bit. Their gradient is that of the same steps written in torch, with
every statistic fitted on the context on the graph. A quantile member's
uniform quantile transform interpolates linearly between the context's
percentiles, so its gradient reaches the query value and the context values
behind the two percentiles on either side of it; beyond the context's range
it is constant. Its SVD components take the gradient of the singular value
decomposition of the filled and scaled context. A power member's
Yeo-Johnson powers take the gradient of their fit, from the implicit
function theorem, and its standardizations and mean fills that of their
moments. A missing value has a gradient of 0. Where context values tie, the
quantile transform's gradient is split among the tied rows in the order the
sort leaves them: only its sum over the tied rows is defined, and that sum
matches a finite difference that moves them together. A column whose powered
variance overflows, as at a scale of $10^{200}$, is constant, as upstream makes
it, and takes no gradient. A column whose power scipy cannot fit while its
standardization holds, as for normal values times $10^{148}$ to $10^{152}$ in
the tests, has the power `NaN`, and what upstream does with it depends on
scikit-learn: from 1.9, each value of 0 or more is missing and each negative
one becomes $-\log(1 - x)$; up to 1.8, the column keeps its values. The pass
follows the scikit-learn installed. When any value of a batch overflows a
power member's transform, upstream clips every value of that batch to the
context's range and transforms it again, so a query's view then depends on
the other queries of its batch; the pass clips its queries in the same way.
The network runs each member with its own feature positional embedding,
drawn from the member's seed as `predict` draws it, and the members'
probabilities are averaged as `predict` averages them. On a CPU, with the checkpoint, 8
members and 200 context rows of 3 columns, with and without missing values,
every member's views equalled those that `predict` reads, and the pass's
means equalled those of `predict` with `kv_cache=False` to within
$1\times 10^{-14}$ of the targets' standard deviation, float64 rounding; against `predict` with its key/value
cache, they agreed within $2.2\times 10^{-7}$ of the targets' standard
deviation, the float32 rounding of the cache. The backward pass runs each
member again rather than keep its activations, so its memory does not grow
with `n_estimators`: on that CPU, with 30 query rows, the backward pass of
the log-likelihood peaked 1.43 GiB above the fitted model with 1 member and
1.34 GiB with 8, when the memory each member freed was returned to the
system; glibc's allocator otherwise keeps it, and the peaks were 1.51 and
2.24 GiB. Inside the network, upstream's one choice that depends on memory
is to retry a call in smaller chunks of rows after it runs out of memory;
the chunks compute the same function, and a recomputation that chunked
differently would save tensors of other shapes, which PyTorch's checkpoint
refuses with an error. In a constant context (see
[Interpretability](../guide/interpretability.md)), a member whose context is
the one it was fitted on reads the key/value cache its fit kept, if it kept
one, and the backward pass recomputes each layer of the queries' pass rather
than keep its activations, whose keys and values of the context take about
twice the cache. On an RTX 5080 capped at 13.5 GiB, with 8 members, 8 normal columns
and 100 queries, the backward pass of the log-likelihood peaked 0.51 GiB
above the fitted model against 3,000 context rows and 1.33 GiB against
8,000, where it ran out of memory before; the means matched `predict` to
within $8.5\times 10^{-5}$ of the targets' standard deviation, and every
gradient was finite. With the context on the graph, it peaked 2.12 GiB
above the fitted model against 200 rows and 5.93 GiB against 1,000.
