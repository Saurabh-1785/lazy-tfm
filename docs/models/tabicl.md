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

Upstream also splits the rows and columns of each stage into chunks, sized
for the memory free on the GPU when the stage starts, and the chunk sizes
change the rounding. Under a plan, LAZY sizes them instead for a quarter of
the allowance, raised to 2 GiB where that is more, but never for more than
the room the plan leaves: the allowance less the network's weights, what the
plan counts for the pass and 512 MiB for the CUDA context. The plan counts,
from the data's shapes, the embeddings it keeps on the GPU, every key/value
cache of the pass's regressor, which upstream allocates in full, and the
caches the model recorded before it; for a prediction, every cache of the
model. The allowance is the whole device's memory times the fraction, 1
unless set, so it includes the CUDA context, which PyTorch does not count;
the context took 329 MiB on the GPU below, and the 512 MiB is fixed, so that
the chunks never depend on a measurement. Where the room is less than
upstream's smallest chunk needs, the chunks are sized for that chunk, and the
model raises a `PerformanceWarning` with the figures (`kv_cache="repr"` or
`kv_cache=False`, fewer context rows, or a larger allowance need less).

The chunks never depend on the memory free, and the members per pass depend
on what this process has allocated, not on other processes. A model therefore
gives the same answer to the bit whether or not another process holds memory
on the GPU, unless that process holds memory the plan counts on. Then
upstream moves embeddings that no longer fit to host memory, or a chunk runs
out of memory and upstream runs the stage again in smaller chunks; either
changes the answer by rounding. So can this process holding more on the GPU
than the plan counts, such as another model's caches or tensors of its own.
After upstream has recovered, a chunk that ran out of memory raises a
`PerformanceWarning`, once per fit or prediction, so that a filter that turns
the warning into an error still lets upstream recover first. On a CPU, an
Apple GPU and an integrated GPU, upstream sizes the chunks itself.
After each fit and prediction, LAZY returns to the system the page-locked
host memory that copies between the GPU and the host used, which PyTorch
would otherwise keep cached.

The table gives what a fit and a prediction cost with 5,000 context rows and
2,000 query rows of random features, 8 members, on an RTX 5080 (16 GB) with
an AMD Ryzen 7 9800X3D, the process capped at 0.85 of the GPU's memory, or at
0.3 in the last row. Peak host memory is the process's peak resident memory
during the fit. Every prediction ran 4 members per pass on the GPU, except in
the last row. A second model fitted in the same process, after the first was
only deleted, started from 1.9 to 2.1 GiB of host memory. On this GPU,
capping the chunks cost no time: at 120 columns the fit took 2.1 s capped and
2.5 s uncapped. Smaller allowances were not measured for that. In every row
but the last, the chunks were sized for a quarter of the allowance, 3,464
MB, beside 1.7 to 8.9 GB that the plans counted. In the last, the caches
alone take 3.2 GB of a 5.1 GB allowance, and the chunks were sized for the
1,226 MB the plan left; the process held up to 99.6% of its allowance on
the GPU.

| Columns | `batch_size` at fit | Where the embeddings waited | Fit | Predict | Peak host memory | Host memory after predict |
| ------: | ------------------: | --------------------------- | --: | ------: | ---------------: | ------------------------: |
| 120 | 8 | GPU | 2.3 s | 0.8 s | 1.7 GiB | 1.9 GiB |
| 520 | 8 | GPU | 6.9 s | 1.7 s | 2.0 GiB | 2.0 GiB |
| 773 | 2 | GPU | 10.0 s | 2.4 s | 2.2 GiB | 2.0 GiB |
| 1,000 | 2 | GPU | 12.7 s | 2.9 s | 2.4 GiB | 2.1 GiB |
| 1,400 | 1 | GPU | 18.3 s | 4.2 s | 2.6 GiB | 2.2 GiB |
| 1,400, capped at 0.3 | 1 | host, with both warnings | 27.1 s | 7.3 s | 6.0 GiB | 2.3 GiB |

At 120, 520 and 773 columns, each model gave the same answer to the bit with
the GPU's free memory reported 5 GiB lower, as another process holding that
much would make it, and so did the last row's. With the process capped at
0.6, each of the three also gave the same answer while the same process held
3 GiB more on the GPU outside PyTorch's allocator, as another process would,
where the allowance and the 3 GiB together fit in the device. The allowance
itself sizes the chunks: at 120 columns, the answers capped at 0.6 and at
0.85 differ by up to 0.31% of a row's 0.1% to 99.9% range.

Where memory the plan counts on is taken, the answer changes. When the
process took 3 GiB more after the plan of a 1,400-column prediction, its
column and row chunks ran out of memory, upstream ran them again at half the
size, the prediction raised one `PerformanceWarning`, and the quantiles moved
by up to 0.26% of a row's range. In the last row, which holds up to 99.6% of its
allowance, even 0.25 GiB more failed the fit: once a transform's caches are
recorded, upstream joins them into one, outside its retries, and that join
ran out of memory.
