# Worked example: Kumo Tabular

{doc}`adding_a_backend` describes the contract a backend meets and the
checklist of what else it needs. This page follows one backend through that
process from start to finish: NVIDIA's Kumo Tabular. The commits below first
move what an existing backend already had into shared code, and then add the
backend itself. We describe what we read
in the upstream package, what we decided from it, and how each piece of the
contract was met, with excerpts from `src/lazy/models/kumo.py`.

| Commit | What it does |
| ------ | ------------ |
| [5c37bd2](https://github.com/biprateep/lazy-tfm/commit/5c37bd2) | Moves TabICL's quantile-head helpers into `lazy.models._quantile_head` |
| [107aa27](https://github.com/biprateep/lazy-tfm/commit/107aa27) | Adds the trimmed mean of the members' quantiles to the base class |
| [b07585c](https://github.com/biprateep/lazy-tfm/commit/b07585c) | Moves TabFM's repository install into `lazy.models._install` |
| [bd0bb9e](https://github.com/biprateep/lazy-tfm/commit/bd0bb9e) | Adds the backend, its checkpoints, tests and documentation |
| [b3c73d1](https://github.com/biprateep/lazy-tfm/commit/b3c73d1) | Fixes what a first review found: the shared network, pickles, `setup` and the trim |
| [0d95e67](https://github.com/biprateep/lazy-tfm/commit/0d95e67) | Withdraws the claim of bit-for-bit chunking |
| [5f17737](https://github.com/biprateep/lazy-tfm/commit/5f17737) to [aa2f8b1](https://github.com/biprateep/lazy-tfm/commit/aa2f8b1) | Follows a second review: no trim under an explicit `transforms`, MPS refused, `n_quantiles_` set at fit, and the new class attributes `context_limit_note` and `setup_needs_name` |

## Reading the upstream model

We started from NVIDIA's announcement and the code of its
`structured-data-models` package (imported as `sdm`). For regression,
`sdm.models.KumoTabular` returns 999 quantiles of the target per query row, at
the levels 0.001 to 0.999, so the backend declares
`native_output = "quantiles"`, as TabICL does. Every member of its ensemble
runs through a *recipe* of preprocessing steps
(`sdm.models.kumo.tabular.recipe.default_recipe`), which cycles the members
through four feature transforms, shuffles and sign-flips their columns and
soft-clips outliers, and the members' quantiles are combined by a mean that
drops the highest and lowest fifth of the members at every level. The weights
are three files in one Hugging Face repository,
`{small,medium,large}/regressor.pt`, at a tagged commit, which upstream
downloads itself. Since the column-wise attention lets each query see only the
context rows, we expected a query's answer not to depend on the other queries.
Chunks of several queries give the same answers to float rounding, and bit
for bit on some CPUs. A query predicted on its own takes a different
matrix-multiply path and differs by about $10^{-6}$ of the quantiles' spread,
and the cached and uncached forward passes differ by up to about
$2\times 10^{-5}$ of the spread on an Intel CPU for a bagged member with
missing values whose columns LAZY permutes. The conformance suite checks its
chunking to that tolerance on a CPU, as it does every backend's (on a GPU
under mixed precision, the backends agree only to float16 rounding; see
{doc}`guide/reproducibility`). The package comes from PyPI with the `kumo`
extra (see "Installing the package" below).

From this reading we made two decisions. The three sizes become three
versions (`v1-large`, the default as it is upstream, `v1-medium` and
`v1-small`), because a version in LAZY is a pinned checkpoint and the sizes
share one recipe. The trimmed mean, which is part of NVIDIA's recipe, stays
under `transforms="auto"`, but we take it over every member of the ensemble
instead of over each call to the model, so that a bagged ensemble, whose
members run one at a time, is combined in the same way as one that runs in a
single call. Under an explicit `transforms`, which drops every model's recipe
extras, the members are combined by a plain mean.

## Sharing before adding

Some of what Kumo needed already existed in another backend, and we moved it
into shared code, a commit for each piece, before writing the backend, so that
there is one copy of each rather than two. TabICL's native grid, its warning
about probability outside that grid, its quantile levels and its
double-precision target scaling became the `QuantileHead` mixin in
`lazy.models._quantile_head`, which TabICL and Kumo both inherit. TabFM's
install of a repository build became `lazy.models._install.install`, which
installs with pip or uv, or prints the `uv add` to run in a uv project's
environment. The
trimmed mean is new to the package, so it went into the base class as a third
`member_combination`, `"quantile_trimmed_average"`, with a hook,
`_predict_members`, that returns each member's quantiles separately so that
the base class can trim over all of them at once, and a hook,
`_member_trim_fraction`, that gives the fraction to trim. A refactor of an
existing backend must not move its predictions, so we ran TabICL's checkpoint
tests on a CPU, its golden file included, which compare the answers to float
rounding, and the `lazy setup` tests, which check that TabFM's install
commands and messages are unchanged.

## The module

### Declaring what the model does

A backend states what its model does natively as class attributes, and the
base class scaffolds the rest. For Kumo, only `none` maps onto one of the
model's own transforms, since its power, robust and rank transforms are fitted
on z-scored and clipped columns and differ from the uniform transforms of the
same names, which LAZY then applies itself. The model has its own outlier clip
and context cache but cannot run members on different rows in one call, so
bagging is scaffolded, one member per call:

```python
class KumoQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    backend = "kumo"
    display_name = "Kumo Tabular"
    extra = "kumo"
    upstream_package = "sdm"
    native_output = "quantiles"
    native_transforms = {"none": "identity"}
    auto_tokens = AUTO_TRANSFORMS
    supports_native_bagging = False
    member_combination = "quantile_trimmed_average"
    kv_cache_modes = (True, False)
    has_softmax = False
    native_outlier_clipping = True
    native_categorical = True
    recommended_max_context = 60_000
    context_limit_note = (
        "was pretrained on tables of up to {limit:,} rows, beyond which its "
        "accuracy has not been measured"
    )
    kv_cache_rtol = 1e-3
    cpu_friendly_versions = ("v1-small",)
    recipes = _RECIPES
    outlier_threshold_key = "outlier_threshold"
```

The context limit is the size of the tables NVIDIA pretrained on, and since
nobody has measured the model beyond it, `context_limit_note` makes the
warning above that size say so rather than that the model degrades, as it
says for LimiX-2.

The constructor takes the uniform parameters with the shared defaults and
stores them verbatim, as in the skeleton on {doc}`adding_a_backend`, with
`version="v1-large"`.

### Pinning the recipe

Upstream's recipe is written out in the module rather than taken from the
installed package (`AUTO_TRANSFORMS`, `AUTO_OUTLIER_THRESHOLD`,
`AUTO_TRIM_FRACTION` and `_PINNED_RECIPE`, assembled by `_recipe`), so that an
upgrade of `sdm` cannot change what `transforms="auto"` runs. It includes
upstream's categorical branch, which a group whose view has categorical
columns (`_categorical_columns`) runs: those columns reach upstream as an
`sdm.TableTensor` whose categorical block holds their codes, and a numeric
group gets a plain tensor. `_RECIPES`, the
class's `recipes`, holds these settings for every version, and
`outlier_threshold_key` names the one that `outlier_threshold="auto"` resolves
to. The recipe maps
onto the uniform parameters: the members' transforms follow `transforms`, the
Latin-square shuffle is present only when `feature_shuffle=True`, and the
two-pass clip only when `outlier_threshold` resolves to a number, and
`_member_trim_fraction` returns the recipe's trim under `transforms="auto"`
and none under an explicit `transforms`. Its output
step sorts each member's quantiles and does not average them, since the
average is LAZY's. A test compares the text of the pinned recipe with
upstream's features recipe, step by step, so that a copy that drifts from
upstream fails.

### Fitting a group

The base class splits the ensemble into groups of members that one call of the
model serves, and `_fit_group` fits one of them. We standardize the target in
double precision first, because the network reads it in single precision,
which would round away a narrow spread about a large offset. The group keeps
its prepared context, and with the cache on it is fitted on the shared
network, under that network's lock (`_lending`), and the context upstream
records there is moved into the group's handle, since other fits use the same
network:

```python
offset, scale = _quantile_head.target_scaling(y)
handle = _KumoGroup(
    n_members=group.n_members,
    seed=group.seed,
    recipe=self._upstream_recipe(group),
    offset=offset,
    scale=scale,
)
handle.context = (X, ((y - offset) / scale).astype(np.float32))
if self.kv_cache:
    handle.cache = self._record(handle)
return handle
```

where `_record` runs upstream's `fit`:

```python
network = self._network()
x, target = self._tensors(*handle.context)
with _lending(network), self._autocast():
    network.fit(
        x=x,
        y=target,
        recipe=handle.recipe,
        num_estimators=handle.n_members,
        estimator_batch_size=_PINNED_RECIPE["estimator_batch_size"],
        generator=self._generator(handle),
    )
    return network._cache
```

The group's seed, which the base class draws for its first member, seeds a
CPU `torch.Generator`, from which the recipe draws the members' column
shuffles and sign flips. Upstream's two steps would draw on the device, where
a CPU and a GPU give different draws for one seed, so the recipe uses
subclasses of them (`_kumo_draws`) that run upstream's draw on an empty copy
of the table on the generator's device, and move the draws to the data's. With the cache off, the handle keeps the prepared
context, and every prediction reruns the whole forward pass with a generator
seeded the same way, so that the members are the same in every chunk.

### Predicting

Because the members combine by a trimmed mean, the base class calls
`_predict_members` rather than `_predict_group`, and the backend returns one
distribution per member. The fitted context is lent to the shared network for
the duration of one prediction (`_lending`), and the quantiles are mapped
back to the units of the target:

```python
if self.kv_cache and handle.cache is None:  # switched on since the fit
    with _locks.network_lock(self):
        self._record_missing(handle)
network = self._network()
(queries,) = self._tensors(X)
with self._autocast():
    if handle.cache is None:
        x, target = self._tensors(*handle.context)
        out = network(
            x_context=x,
            y_context=target,
            x_query=queries,
            recipe=handle.recipe,
            num_estimators=handle.n_members,
            estimator_batch_size=_PINNED_RECIPE["estimator_batch_size"],
            generator=self._generator(handle),
        )
    else:
        with _lending(network, handle.cache):
            out = network.predict(queries)
quantiles = out.numerical.double().cpu().numpy()
if quantiles.shape[-1] != self.n_quantiles_:
    raise RuntimeError(...)
levels = _quantile_head.quantile_levels(self.n_quantiles_)
return [
    distributions.QuantileDistribution(
        levels, member * handle.scale + handle.offset
    )
    for member in quantiles
]
```

The number of quantiles, 999 at the pinned commit, is set as `n_quantiles_`
at `fit`, since a prediction must not change the estimator, and a network that
answers with another number raises. The base class checks every member's
answer against the contract (a `QuantileDistribution` with one row per query)
and trims over all of them.
`_predict_group` is still implemented, as the contract requires, as the
trimmed mean of the group's own members.

### The network

`_network_loader` returns float32 and the module's `_load_network`, which
`_read_network` calls. `_load_network` builds `sdm.models.KumoTabular` for
the version's size on PyTorch's meta device, which allocates no memory, and
assigns the tensors of the pinned checkpoint file to it, as upstream does for
its own download. The base class's `_network` holds the network in
`lazy.models._weights` under a key of the backend, version, file, revision,
device, precision and loader, so every fit with the same weights runs on one
network, and the estimator keeps its own reference, which pickling drops.
Since upstream keeps the context of its last fit on the network, every fit on
the shared network and every prediction from a group's cache holds a lock on
that network, so that two threads never see each other's context. A pickle also leaves out each group's
cache, which can run to gigabytes and lives on the device it was fitted on
(`_pickled_handle`), and keeps the group's context instead, from which
`_rebuild_caches` records the same cache again before the first prediction
after unpickling, on the device then in use. The weights stay in single
precision, and `mixed_precision` only switches on upstream's float16 autocast,
as NVIDIA runs the model.

### Installing the package

The `kumo` extra in `pyproject.toml` requires `structured-data-models>=0.3.0,<0.4`,
and joins the `all` extra. The backend keeps the default `setup` hook, which
does nothing, since the extra installs everything it needs. `_import_backend` imports
`upstream_package`, which tells a user without `sdm` to install the extra, and
then refuses a package called `sdm` that has no `KumoTabular`. Since `sdm`
ships no type information, it also joins the modules mypy may miss.

## Registering and pinning

One line in `src/lazy/models/registry.py` registers the class, which puts it
in `LazyModel`, `LazyEnsembleModel` and both conformance suites, and the class
is exported from `lazy` and `lazy.models` beside the others. The three
checkpoints are pinned in `src/lazy/models/_hub.py`, one entry per size, all
at the commit the repository's `v1.0.1` tag points to:

```python
Checkpoint(
    backend="kumo",
    version="v1-large",
    repo_id="nvidia/Kumo-Tabular",
    package="structured-data-models",
    filename="large/regressor.pt",
    revision="3c3e10bbdb590ace29e7026847f92db3c603096d",
    license_note=_KUMO_LICENSE,
    size_note="~860 MB. Pretrained on tables of up to 60,000 rows.",
    display_name="Kumo Tabular Large",
    parameters=215_683_543,
    size_bytes=862_909_259,
    license_name="OpenMDW-1.1",
    gpu="recommended",
    cpu="no",
),
```

The parameter counts are summed over the tensors of each checkpoint file, and
the sizes are those the Hub reports at the pinned revision. The `gpu` and
`cpu` fields come from timing upstream on the 20-core Arm CPU of an NVIDIA
GB10, where eight members on 1,000 context rows and 1,000 queries took 9 s
with the small size against 28 s and 33 s with the medium and large ones. We
therefore mark only `v1-small` as CPU-friendly.
`DEFAULT_VERSIONS` gains `"kumo": "v1-large"`.

## Tests

`tests/lazy/test_backend_completeness.py` lists everything a registered
backend still lacks, and we worked through its list until it passed. The fake
upstream, `tests/lazy/fakes/kumo.py`, subclasses upstream's own `ICLModel`
with a forward pass that answers from the processed features alone, so that
the backend's code and upstream's recipe, ensembling and context cache all run
as they do on the real model, on a CPU and in seconds. It records each group's
rows and standardized targets for the bagging tests, and the behavioral
conformance suite (seeds, chunking, the cache, transforms, bagging, pickling)
then runs on Kumo with no checkpoint. The fake needs `sdm` and skips without
it. The golden file, `tests/lazy/golden/kumo.npz`, was recorded once on a CPU
with `tests/lazy/record_golden.py kumo`, at the small size with five members,
the fewest from which the trimmed mean drops one at each end. It was
recorded again, once, when the tails of every quantile distribution were spread
over one quantile spacing, which moved its densities only beyond the outermost
quantiles. The CPU
settings, the golden tolerance and the real-weights entry of the
shared-network test are one line each. `tests/lazy/test_kumo.py` holds what is
particular to Kumo: the pinned recipe against upstream's, and, with the
checkpoint, the backend's answer against upstream's own call on the same
context and seed. The `lazy setup` tests gained Kumo's install.

## Documentation

The model page, {doc}`models/kumo`, follows the others, with the creators'
defaults next to LAZY's, the standardizations the model applies, and where
LAZY differs. It joins the toctree of {doc}`models/index`, whose table of the
models, like the table of backends in {doc}`guide/interface`, is written by
`docs/conf.py` from the checkpoints' fields and the class's `method_note`, so
neither was edited by hand. The install commands on {doc}`installation`, the
license notes, the list of concrete classes and the changelog were updated by
hand.

## Checking the result

The default suite passes, as does the suite of checkpoint tests on a CPU
(`LAZY_RUN_CHECKPOINT_TESTS=1`), and the documentation builds with warnings
treated as errors. On a CPU, LAZY's answer with the small size matches
upstream's own call to about $3\times 10^{-7}$ in the units of the target on
our test problem, which we attribute to upstream taking its trimmed mean in
single precision and LAZY in double precision. On a GPU with mixed precision,
the cached and uncached quantiles of the large size differ by at most
$5\times 10^{-4}$ in the units of the target (0.7% of a row's quantile spread)
on the 50 test rows of the golden problem, which we attribute to float16
rounding.
