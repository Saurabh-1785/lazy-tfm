# TabICL

TabICLv2, from Inria's SODA team, is a tabular foundation model pretrained on
synthetic datasets. It works in three stages: it first embeds each column with
a set transformer, then compresses each row into a fixed-size vector with a
row-wise transformer, and finally passes the rows to a transformer that does
in-context learning, in which the query rows attend to the context rows. For
regression it predicts 999 quantiles of the target, at levels 0.001 to 0.999,
from which LAZY builds the distribution. It is small (29 million parameters),
quick on a CPU and released under a permissive license, which makes it the
model we recommend without a GPU.

```python
model = lazy.LazyModel("tabicl")
```

**Papers:** TabICL ([Qu et al. 2025](https://arxiv.org/abs/2502.05564)) and
TabICLv2 ([Qu et al. 2026](https://arxiv.org/abs/2602.11139)). **Code:**
[soda-inria/tabicl](https://github.com/soda-inria/tabicl). **Documentation:**
[tabicl.readthedocs.io](https://tabicl.readthedocs.io/en/latest/).
**Weights:** [jingang/TabICL on Hugging
Face](https://huggingface.co/jingang/TabICL), under the BSD-3-Clause license.

## Defaults

The table lists the creators' defaults in their `TabICLRegressor`, next to
LAZY's.

| Setting | Creators' default | LAZY default |
| ------- | ----------------- | ------------ |
| Ensemble members | 8, silently fewer for tables with fewer than 4 features | `n_estimators=8`, exactly |
| Feature preprocessing | none and a power transform, alternating | the same (`transforms="auto"`) |
| Feature shuffling | Latin-square permutations | the same (`feature_shuffle=True`) |
| Softmax temperature | none (the output is quantiles) | none (`softmax_temperature="auto"`) |
| Outlier clipping | soft clip at 4 standard deviations | the same (`outlier_threshold="auto"`) |
| Categorical columns | ordinal-encoded when the input marks them | off: every column is numeric |
| Key/value cache | off | on (`kv_cache=True`) |
| Mixed precision | on a GPU above 1,024 rows or 60 features | on for every CUDA GPU run, off on an Apple GPU (`mixed_precision=True`) |
| Random seed | 42 | `random_state=0` |
| Row subsampling | none | none (`bag_size=None`) |

## Built-in standardizations

TabICL z-scores the target with the mean and standard deviation of the context
(a bag whose targets are all equal is left unscaled) and maps the predicted
quantiles back to the original units. The features go through a fixed pipeline before the network: missing values are imputed with
the column mean, constant columns are dropped, every column is z-scored on the
context and clipped at 100 standard deviations, then each member applies its
own transform (none, or a power transform) and soft-clips outliers at 4
standard deviations. LAZY keeps all of these.

## Where LAZY differs

Most of the settings that affect a prediction are the creators'. We run
exactly `n_estimators` members: when a table has so few features that TabICL
cannot form eight distinct combinations of column order and transform, it
quietly runs fewer, and LAZY adds members to make up the count. We also fix
the order of the members, which upstream takes from a Python set and which can
therefore change between sessions. We use the same seed (0) as every other
model rather than TabICL's 42, and we treat every column as numeric. LAZY also
caches the context's keys and values and uses mixed precision on every CUDA
GPU run rather than only for large tables, both of which change the predictions
only by rounding. The distribution itself is the piecewise-linear cumulative
distribution through the 999 quantiles, with the 0.1% of probability beyond
each outermost quantile spread evenly over one quantile spacing past it,
rather than in the exponential tails TabICL uses for its own sampling. This
keeps a fine grid free of a spike at the outermost quantile, and where the two
outermost quantiles coincide, the nearest spacing that is not zero is used. Its native grid is 1,500 equal bins over the
range of the context targets, padded by 25% on each side. Under an explicit
`transforms`, the soft clip is off unless `outlier_threshold` is given.

## Memory on a GPU

TabICL embeds every column, and four tokens of its own, for every row it is
given, and holds these embeddings in float32 until its row-wise stage has read
them: 512 bytes per column per row for each member. Upstream embeds the
members of one transform together, at most four of the default eight, so
5,000 rows by 1,000 columns take 2.6 GB per member and 10 GB for four. A fit
with `kv_cache=True` embeds the context rows and records each member's
key/value cache on the GPU, in half precision under mixed precision; a
prediction then embeds only its queries. Without a cache, each prediction
embeds the context and its queries together.

On a CUDA GPU with memory of its own, LAZY sets upstream's `batch_size`, the
most members per pass, to the largest of 8, 4, 2 or 1 whose embeddings,
beside the caches of the members recorded before them, take at most 0.6 of
the memory the process may still allocate. That is the process's allowance,
the device's memory times any fraction set with
`torch.cuda.set_per_process_memory_fraction`, less what this process has
allocated, its other models included, and not less what other processes
hold. The fit plans for its context, and each call to predict plans again
for its own rows, with every cache of the model then resident; the
regressors keep the fit's plan. The embeddings stay on the GPU, unless the
device's free memory has fallen short of them by the time the stage runs,
when upstream moves them to host memory.

When the caches alone take more than that share, the model raises a
{class}`PerformanceWarning <lazy.models.PerformanceWarning>` (`kv_cache="repr"`,
`kv_cache=False` or fewer context rows need less), and plans the embeddings
against the share alone. When not even one member's embeddings fit, they
wait in host memory, one member at a time (`batch_size=1`), and the model
raises a `PerformanceWarning` that gives their size; fewer columns keep them
on the GPU, through `max_features` or a reducer before the model. Fewer
members per pass change the answers by the rounding of mixed precision.

`provenance_["tabicl"]["groups"]` records, for each regressor, the plan of
its context pass: the `"batch_size"` and where the plan put the embeddings
(`"planned_offload"`: `"device"`, `"host"`, or `None` on a device LAZY does
not plan for). Both are `None` for a regressor without a cache, which runs
no pass at fit. On a CPU, on an Apple GPU and on an integrated GPU that
shares the system's memory, LAZY does not plan: upstream's own choice
stands, and each pass takes every member of one transform. A model fitted
on a CPU and restored from a pickle on a GPU, or the reverse, plans its
context pass again when it rebuilds its caches, at its first prediction, and
`provenance_` records the new plan; so does a model pickled before LAZY
planned, which holds upstream's own choice on a GPU too.

Upstream also splits the rows of each stage into chunks, sized for the
memory free on the GPU when the stage starts, and the chunk sizes change the
rounding. LAZY sizes them for at most a quarter of the process's allowance,
or 2 GiB where that is more, within the allowance. With both, the members
per pass and the chunks depend only on the data, the settings and what this
process holds, not on other processes. A model therefore gives the same
answer to the bit whether or not another process holds memory on the GPU, as
long as that much is actually free at each stage, beside the model's own
embeddings and caches; where it is not, upstream moves embeddings to host
memory or splits a chunk again, which changes the answer by rounding.
After each fit and prediction, LAZY returns to the system the page-locked
host memory that copies between the GPU and the host used, which PyTorch
would otherwise keep cached.

The table gives what a fit cost with 5,000 context rows of random features,
8 members, on an RTX 5080 (16 GB, the process capped at 0.85 of it) with an
AMD Ryzen 7 9800X3D. Host memory is the process's peak resident memory during
the fit. On this GPU, capping the chunks cost no time: at 120 columns the fit
took 2.1 s capped and 2.5 s uncapped. Smaller allowances were not measured.

| Columns | `batch_size` | Where the embeddings waited | Fit | Peak host memory |
| ------: | -----------: | --------------------------- | --: | ---------------: |
| 120 | 8 | GPU | 2.3 s | 1.7 GiB |
| 520 | 8 | GPU | 6.8 s | 2.0 GiB |
| 773 | 2 | GPU | 10.1 s | 2.2 GiB |
| 1,000 | 2 | GPU | 12.9 s | 2.4 GiB |
| 1,400 | 1 | GPU | 18.5 s | 2.6 GiB |
