# Adding a backend

A backend is one pretrained in-context model behind LAZY's shared interface.
It lives in its own module in `src/lazy/models/` as a subclass of
{class}`~lazy.models.ContextEnsembleEstimator`, which already does everything
the models have in common: it validates the parameters, fetches the pinned
checkpoint, plans the ensemble members, draws their bags, applies the
transforms a model lacks, chunks the queries, shows the progress bar and
combines the members' answers. The subclass declares what its model does
natively and the recipe it pins, as class attributes, and implements three
methods. This page
describes the contract those methods must meet, gives a skeleton module, and
lists everything else a new backend needs, all of which the test suite
checks. {doc}`adding_a_backend_kumo` follows one backend, NVIDIA's Kumo
Tabular, through every step. A backend can also live in a package of its
own, outside lazy-tfm, as [the last section](#a-backend-in-its-own-package)
describes.

## The contract

A backend declares its model's capabilities as class attributes
(`native_output`, `native_transforms`, `auto_tokens`,
`supports_native_bagging`, `member_combination`, `kv_cache_modes`,
`has_softmax`, `native_outlier_clipping` and the rest, documented on
{class}`~lazy.models.ContextEnsembleEstimator`) and implements `_fit_group`,
`_predict_group` and `_native_grid`. Its constructor takes every uniform
parameter as a keyword with the shared default, stores each one verbatim, and
takes nothing else positionally and gives every parameter a default, so that `cls()` builds a working estimator; `register` refuses a class that falls
short of this.

The backend also names its upstream package and pins its recipe as class
attributes. `upstream_package` is the package that `_import_backend` imports,
naming the pip extra when it is missing; a backend whose package needs more
than an import overrides `_import_backend` (Kumo Tabular checks that the
`sdm` it found is NVIDIA's, and LimiX loads its downloaded source). `recipes`
maps each version to its recipe: every upstream setting that changes a
prediction, read from upstream for that checkpoint, so that an upgrade of the
package cannot change it. `_pinned_recipe(version)` returns it read-only. The
recipe settings that `softmax_temperature="auto"` and
`outlier_threshold="auto"` resolve to are named by `softmax_temperature_key`
and `outlier_threshold_key`; None, the default, means no softmax temperature
or no clip.

The base class splits the ensemble into groups of members that one call of
the model can serve together (a member with a transform the model does not
implement, a bag the model cannot draw itself, or its own subset of the
columns under `max_features`, is a group of its own).
The base class permutes the columns of such a member under
`feature_shuffle=True`, unless the backend declares
`native_feature_shuffle = True`, as LimiX-2 does: its model then shuffles that
member's columns itself, as it shuffles the members that share a call.
`_fit_group` receives one group's prepared context and returns a *handle*,
which can be any object: the base class keeps it in `handles_` and passes it
back, unchanged, to `_predict_group` for every chunk of queries. A fit may
also set fitted attributes of its own (TabPFN records its bucket borders,
TabFM resolves its bins and its inference path), lower `kv_cache_` to the mode
that actually ran, and add keys to `provenance_`. It may not change the
members, their rows or their seeds, which the base class has already planned
and recorded.

A categorical column reaches `_fit_group` and `_predict_group` as its codes,
0 to k - 1, with NaN for a missing category; the scaffolded transforms and the
soft clip leave it alone. A backend whose model encodes categories itself
declares `native_categorical = True` and hands the model
`self._categorical_columns(group)`, which says which columns of the group's view
hold codes (TabPFN passes their positions as `categorical_features_indices`,
Kumo Tabular a categorical block). One that declares `False` lets its model read
the codes as numbers. Every backend declares one or the other.

What a backend must do around the whole fit goes in
`_before_fit`, which runs once the package is imported and before any
parameter is validated (TabFM clips the context targets to its bins' support
there), and `_after_fit`, which runs once the fit has succeeded and
`provenance_` is checked (LimiX records each member's pipeline there), rather
than in an override of `_fit`.

`_predict_group` receives a chunk of prepared queries and must return a
{mod}`lazy.distributions` object of the kind `native_output` declares (a
{class}`~lazy.distributions.HistogramDistribution`, or a mixture of them, for
`"histogram"`; a {class}`~lazy.distributions.QuantileDistribution` for
`"quantiles"`), with exactly one row per query. The base class checks both on
every call and raises a `TypeError` or `RuntimeError` naming the backend
otherwise. A query's answer must not depend on the other queries in its
chunk, and a prediction must leave the handle as it found it, so that the
cache and chunking tests can compare answers to float rounding. A model that
combines its members by a trimmed mean of their quantiles
(`member_combination="quantile_trimmed_average"`) also implements
`_predict_members`, which returns each member's answer separately, and
`_member_trim_fraction`, which returns the fraction of members to drop from
each tail (Kumo Tabular reads it from its recipe). The base class then trims
over every member of the ensemble at once, so that a bagged ensemble, where
every member is a group of its own, is trimmed the same way as one that runs
in a single call.

A backend may also implement `_forward_group`, its prediction on torch's
autograd graph, for gradient attributions and adapters; its docstring states
the contract. It takes a keyword `context_moves`, true when the context may
hold other values than the fit's, as while an adaptive reducer trains, and
passed only then, so a pass written before it still serves the gradient
methods; an adaptive reducer refuses a backend whose hook does not take it.
When it is true, every step that the backend's package fitted on the fit's
context is fitted again on the context passed, as a fit on it would fit it:
`lazy.testing`'s `the_gradient_pass_follows_a_context_that_moves` checks that
the pass on a context moved nonlinearly gives the means of `predict` of the
model fitted on it. It also takes a keyword `members`, the positions in the
group of the members to run, passed only when some but not all of the
group's members run, as at an adaptive reducer's training step
(`members_per_step`); the pass then runs those members alone and combines
them as it combines the group's, each member counted once. An adaptive
reducer refuses, before it fits anything, a backend whose hook does not take
it, if some group holds more than one member, unless
`members_per_step=None`. A member keeps its own randomness, such as its
column order or its seed: `lazy.models._differentiable.member_runs` maps
members to the runs of a package that runs fewer members than the group
serves. `lazy.testing`'s `the_gradient_pass_runs_the_members_it_is_given`
checks that two single members of a group give different passes, and,
unless the backend sets `members_pool_as_groups = False` (TabFM, whose
members average their logits), that the pass of both is the two combined as
`member_combination` combines groups. TabPFN's builds on upstream's
`differentiable_input`;
TabICL's writes upstream's preprocessing in torch, fitting upstream's encoder
and ensemble generator again on a context that moves, and runs its network's
training forward, which gives the inference forward's quantiles; LimiX-2's refits
each member's pipeline on the context passed and runs its network outside
inference mode;
TabFM's fits each level's classifier on the detached context, for its
preprocessing, column orders and class shifts, and runs the backbone on
features it makes again in torch. A model that trims over its members implements `_forward_members`
instead, as it implements `_predict_members`; Kumo Tabular's fits upstream's
recipe for its draws and fitted statistics and makes its features again in
torch, since the recipe changes its tensors in place.

A pass that runs the transforms and the clip of its own package returns
True from `_differentiates_own_recipe` for the fits it covers, and
`_check_differentiable` then accepts them; without it, a fit with a transform
or a clip of the package is refused. TabPFN's covers v3.5's recipe and its
soft clip: it adds the fingerprint and softly clips the raw columns as
upstream's `predict` does, before upstream's differentiable input. TabICL's
covers its `"none"` and `"power"` members and its clip: it writes them in
torch, and fits a `"power"` member's Yeo-Johnson powers again for a context
that moves, with the gradient of their fit
(`_differentiable.yeo_johnson_lambda`). TabFM's covers the same members and
clip, which TabFM shares with TabICL (`_differentiable.ensemble_views`), and
its members' subsets of the columns; it fits every level's classifier on the
context at hand, and takes the views' values from upstream's fit, with the
gradient of the torch steps (`_differentiable.pinned`), so that the network
reads what `predict` hands it, to the bit. Causilo's covers the recipes of
both versions: it writes their views in torch and runs every member of
upstream's plan, which, on a context that moves, upstream's own preparation
of a fit's context makes again on it (the columns retained, their order and
ties, and each member's signs). The Gaussian ranks of the context are steps, so it takes
them, and the constants fitted from them, from upstream's own fit on the
context at hand. Its other statistics take their values from upstream's fit
too, with the gradient of the same arithmetic in torch, so each view is
upstream's to the bit. Kumo
Tabular's covers its recipe and its clip: each fitted statistic (a power, a
median, a bound, a rank knot) takes upstream's value, read from the recipe
fitted on the context at hand, with the gradient of the same statistic
computed in torch (`_differentiable.pinned`), so each member's features are
upstream's bit for bit. LimiX-2's
covers every pipeline of its recipe: it takes each view's values from
upstream's pipeline refitted on the context, and their gradient from the same
steps written in torch (`_differentiable.pinned`).

A backend whose pass covers some of its versions only lists them in
`differentiable_versions`; the pass of another version raises
`NotImplementedError`, and the gradient checks of `lazy.testing` skip it.

A network that ranks each query cell among the context's values of its
column, as TabPFN v3.5 and Causilo 1.5 do, has a zero gradient in the query
between those values. Its backend lists those versions in `ranking_versions`,
and its `_forward_group` smooths the query rows' ranks while
`_differentiable.rank_smoothing()` returns an `n_points`, adding
`_differentiable.soft_rank_offsets` to the exact counts. Its query rows
are then `n_points` blocks of the same rows, one point of each row's path per
block, from which `soft_rank_offsets` sizes each row's bandwidth. The
interpretability guide gives the smoothed rank and its bandwidth.

A backend whose pass reads a missing value, `NaN`, as its `predict` reads
it, with a gradient of 0 in that value, sets `differentiable_missing = True`.
TabPFN's, TabICL's and TabFM's do: TabICL's and TabFM's fill it with its
context column's mean (`_differentiable.mean_filled`), as upstream's imputer
does. Without the flag, `_differentiable_density` refuses a `NaN`.

A backend that computes in bfloat16 under `mixed_precision` sets
`mixed_precision_dtype = "bfloat16"`, as TabFM does; the default is
`"float16"`. Under `mixed_precision`, a forward pass and `predict` round
along different paths, and `_context_rounding` allows the context check of
`lazy.interp` 8 unit roundoffs of that type (2^-8 of the targets' scale for
float16, 2^-5 for bfloat16) in place of 1e-3.

Every prediction reaches the model through those two methods. The base class
cuts the queries into chunks, under one progress bar per call, and works
every prediction method from the distributions that `_distribution_chunks`
yields: the densities (tabulated by `_tabulate`), the native distributions,
quantiles, intervals and PIT values. A
backend overrides none of these, since the others would bypass an override of
one. In particular `_predict_distribution` is derived from
`_distribution_chunks`, so a backend that overrode only the former would be
bypassed by `predict_quantiles`, `predict_interval` and `predict_pit`. A
model that must see every query in one call sets `chunks_queries = False`, as
TabFM does.

`provenance_` records which weights, which code and which ensemble produced a
set of numbers. The default `_load_checkpoint` sets it from
`Checkpoint.provenance` (in `lazy.models._hub`), the base class adds the
resolved uniform settings, and a fit must end with every key in
`lazy.models._ensemble.REQUIRED_PROVENANCE`, which the backend tests check.
A backend that overrides `_load_checkpoint`, for instance to load its weights
lazily, must still record the checkpoint's keys.

A fitted estimator must survive pickling and give the same predictions
afterwards. A network shared between estimators through `lazy.models._weights`
should not travel with it. A backend that loads its network itself, rather
than handing the checkpoint to upstream, calls `_network` and implements two
methods: `_network_loader` returns the precision of the weights and the
function that loads them, which together with the backend, version,
checkpoint and device file the network in the cache, and `_read_network`
loads it from a checkpoint path onto `device_`. `_network` keeps the
network on the estimator, which drops it on pickling and finds it again on
first use, so a pickle does not carry gigabytes of weights (TabFM, LimiX and
Kumo Tabular do this). TabPFN loads its network the same way and hands it to
each upstream regressor as a model spec; its pickle leaves the network out
and hands it to the regressors again on unpickling.

A pickle also leaves out each handle's key/value cache. A cache holds the
network's work on the context rows. It can be many times the size of the
context, and the context rebuilds it. A backend with a cache implements two
hooks:

- `_pickled_handle(handle)` returns a copy of a handle without its cache. It
  keeps what rebuilds the cache, such as the context.
- `_rebuild_caches()` records the caches again. The base class calls it
  before the first prediction of an unpickled model, under the estimator's
  lock, so threads that predict at once rebuild once. If it raises, the next
  prediction calls it again, so it must be safe to run twice.

Kumo Tabular's hooks show the pattern:

```python
def _pickled_handle(self, handle):
    return dataclasses.replace(handle, cache=None)

def _rebuild_caches(self):
    for handle in self.handles_:
        self._record_missing(handle)
```

TabICL, Kumo Tabular and LimiX-2 implement both hooks. A backend whose
handles hold no cache keeps the defaults, which pickle a handle whole and
rebuild nothing. TabPFN's regressors still pickle their caches.
`copy.deepcopy` goes through the same hooks, so a deep copy also rebuilds
its caches.

The base class resolves `device` into `device_` (`"cpu"`, `"cuda"`, `"cuda:<index>"` or
`"mps"`) before the checkpoint is loaded, and sets `mixed_precision_` only on
CUDA; a backend runs on `device_`, in float32 unless `mixed_precision_` is set.
A backend whose model or settings cannot run on a device overrides
`_device_problem(device)` to return the reason as a clause (TabPFN's
`kv_cache="fp8"` on `"mps"`, or Kumo Tabular on MPS before macOS 26.6.2,
which writes wrong products into strided views). The base class then runs the
model on the CPU with a warning under `device="auto"`, and raises a
`ValueError` before the checkpoint is loaded when the device was named
outright.

A backend runs on CUDA, on an Apple GPU (MPS) and on the CPU, and these rules
keep it there:

- Nothing in float64 or float8 goes to the device, since MPS has neither.
  Work that needs float64 runs on the CPU (TabPFN's bucket softmax moves its
  logits there first), and a float64 array is cast as it moves
  (`tensor.to(device, dtype)`, as `_icl_stream` does).
- Memory is freed and measured through `_device.release_memory` and
  `_device.free_memory`, never through `torch.cuda`, which only
  `_device.py` and `_weights.py` call; `test_device.py` checks this.
- Random draws use a CPU generator and move to the device, so that every
  device gives the same ensemble for one seed.
- Autocast and reduced precision run only where `mixed_precision_` is set.
  `_fit` and `_predict_chunk` run inside `_ensemble.own_precision`, which
  turns off the caller's autocast and gives each device torch's default
  autocast type. An autocast that the backend opens itself names its type
  (`dtype=torch.float16` on CUDA), since one without a type takes the type
  of the autocast around it, as in a differentiable pass under the caller's
  autocast.
- Where upstream fails on a device, `_device_problem` names it; where it may
  run but give wrong answers there, `_device_problem` rules that out too,
  as Kumo Tabular does on MPS before macOS 26.6.2.

Outputs that are finite do not show that a device is right: Kumo Tabular
once gave finite, wrong answers on MPS. The checkpoint test
`test_auto_on_an_apple_gpu_answers_as_the_cpu_does` compares every backend
in `golden_data.RECORDED_PARAMS` on MPS with the CPU. It runs on a Mac with
`LAZY_RUN_CHECKPOINT_TESTS=1`, by hand or through the Apple-GPU workflow
(see `CONTRIBUTING.md`).

An estimator unpickled under `device="auto"` resolves `device_` and
`mixed_precision_` again on the machine at hand, so a model fitted on a GPU
predicts on the CPU where there is none. A backend whose handles hold the
device moves them to the new `device_` in its own `__setstate__` (TabICL and
TabPFN move their upstream regressors). For the move from a GPU to work,
handles that hold device tensors must pickle them so that they load on a
CPU. TabICL's handles hold no cache when pickled; TabPFN writes its
regressors with `torch.save` and reads them with
`torch.load(..., map_location="cpu")`. A backend whose `_recipe` records
a setting that follows the device returns it, recomputed, from
`_relocated_provenance` (TabICL's `use_amp`, Kumo Tabular's autocast dtype and
TabPFN's inference precision).

## Hooks for the rest of the package

Code shared by every backend never names one. Where a backend needs more than
the contract above from the rest of the package, it overrides a hook that the
package calls on every registered class, and each hook does nothing by
default. The class attribute `cpu_note` is a clause that the warning about
running on a CPU appends after "runs slowly on CPU" (TabPFN's says how many
context rows it accepts there), and `context_limit_note` says what is known
of the model's context limit, `recommended_max_context`, in the warning about
a larger context (LimiX-2 degrades beyond it, while Kumo Tabular was only
pretrained up to it); without one, the warning says the model degrades. The
classmethod `prefetch` fetches what the
model needs beside its weights, and {func}`~lazy.models.download_checkpoint` and
{func}`~lazy.models.is_cached` call it, so that a job on a cluster can find
everything in the cache (LimiX downloads its source, which is not on PyPI).
`clear_upstream_caches` empties the caches the upstream package keeps of its
own, and {func}`~lazy.models.clear_model_cache` calls it (TabPFN keeps the last
checkpoint it read in memory). `setup` completes an install that the pip extra
cannot, and `lazy setup` runs it for every backend, or for those named on its
command line: it prints a line saying what it did, skips a backend whose extra
is not installed, and returns whether the backend is complete (TabFM installs
its repository build, and LimiX downloads its source).

## Classes

A backend classifies once it implements `_fit_class_group` and
`_predict_class_group`, the class counterparts of `_fit_group` and
`_predict_group` (see {doc}`guide/classification`). Let
`width = self._group_n_classes()` (equal to `self.n_classes_` outside
opt-in ECOC). `_fit_class_group` gets the group's prepared context and its
classes as codes in `[0, width)`, and returns a handle; `_predict_class_group`
returns each query's log-probability of each class, shape `(n_queries, width)`,
`-inf` for a class its context lacked. The shared layer reads the labels,
stratifies the bags by class, and averages the groups' probabilities by their
members' weights. `class_shuffle` asks the model to present the classes in its
own order to each member, as its classifier does.

Every version the backend classifies with is listed in the class attribute
`max_classes`, mapped to the number of classes its model takes; a version
whose package goes further lists in `many_classes` how, `"hierarchical"` or
`"ecoc"`. A target with more classes than a version takes refuses before any
weights load unless `many_classes` covers it or the caller passes
`class_extension="ecoc"` to run LAZY's shared base-`M` ECOC reduction.
A backend without the two class hooks refuses classes with
`NotImplementedError`, also before loading. Implementing `_forward_class_group`
to return a {class}`~lazy.models._differentiable.TorchCategorical` enables
gradient attributions and adaptive reducer training for classifiers;
{mod}`lazy.testing` checks class predictions and gradients via
`the_class_gradient_pass_matches_predict`, and verifies that a single-class
context loads no weights.

## A skeleton

The module below is a starting point for a model called MyModel, whose
package `mymodel` is assumed to offer a regressor that predicts bucket
probabilities. Every name from `mymodel` is a stand-in for the real upstream
API. Here the regressor returns its bucket edges already in the target's
units, with probabilities. The skeleton's `_native_grid` joins every member
group's edges with `native_grid` from `lazy.models._bucket_head`. That module
also holds `bucket_edges`, which maps standardized borders to the target's
units, and `softmax`, which turns logits into probabilities, for a model that
returns those instead.

```python
"""Target distributions from MyModel's bucket probabilities."""

from __future__ import annotations

from typing import Any

from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _bucket_head
from lazy.models import _ensemble
from lazy.models import _members
from lazy.models import _progress

_RECIPES: dict[str, dict[str, Any]] = {
    "v1": {"softmax_temperature": 0.9, "n_buckets": 1000},
}
"""Every upstream setting that changes a prediction, pinned per version so that
an upgrade of mymodel cannot change what "auto" runs.
"""


class MyModelHistogram(_ensemble.ContextEnsembleEstimator):
    """Target distributions from MyModel's bucket probabilities."""

    backend = "mymodel"
    display_name = "MyModel"
    method_note = "Bucket masses of MyModel's regression head."
    extra = "mymodel"
    native_output = "histogram"
    native_transforms = {"none": "none"}
    auto_tokens = ("none",)
    upstream_package = "mymodel"
    recipes = _RECIPES
    softmax_temperature_key = "softmax_temperature"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v1",
        n_estimators: int = 8,
        transforms: str | tuple[str, ...] = "auto",
        feature_shuffle: bool = True,
        max_features: int | float | None = None,
        bag_size: int | float | None = None,
        kv_cache: bool = True,
        y_grid: grid_lib.GridLike = None,
        categorical_features: Any = "from_dtype",
        device: str = "auto",
        random_state: int | None = 0,
        chunk_size: int = 8_192,
        softmax_temperature: float | str = "auto",
        mixed_precision: bool = True,
        outlier_threshold: float | str | None = "auto",
        progress: _progress.Progress = "auto",
        verbose: bool = False,
        task: str = "auto",
        class_shuffle: bool = True,
        class_prior: Any = "context",
    ):
        self.version = version
        self.n_estimators = n_estimators
        self.transforms = transforms
        self.feature_shuffle = feature_shuffle
        self.max_features = max_features
        self.bag_size = bag_size
        self.kv_cache = kv_cache
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.device = device
        self.random_state = random_state
        self.chunk_size = chunk_size
        self.softmax_temperature = softmax_temperature
        self.mixed_precision = mixed_precision
        self.outlier_threshold = outlier_threshold
        self.progress = progress
        self.verbose = verbose
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> Any:
        recipe = self._pinned_recipe(self.version)
        regressor = self._import_backend().Regressor(
            checkpoint=self.checkpoint_,
            device=self.device_,
            n_estimators=group.n_members,
            seed=group.seed,
            softmax_temperature=self._temperature(),
            n_buckets=recipe["n_buckets"],
        )
        return regressor.fit(X, y)

    def _predict_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> distributions.Distribution:
        edges, probabilities = handle.predict_buckets(X)
        return distributions.HistogramDistribution(edges, probabilities)

    def _native_grid(self) -> grid_lib.Grid:
        return _bucket_head.native_grid(
            handle.edges for handle in self.handles_
        )
```

The class joins the tuple of lazy's own backends in
`src/lazy/models/registry.py`, and its checkpoint is pinned in
`src/lazy/models/_hub.py`, as an entry in `CHECKPOINTS` with a full commit
hash as its `revision` and an entry in `DEFAULT_VERSIONS`. Registering checks
the class against the contract, and refuses a version without a full commit
hash or a recipe. Registering is what
puts the backend in `LazyModel`, `LazyEnsembleModel`, `list_estimators` and
both conformance suites. It also puts the backend in the tables of the models
on {doc}`models/index` and {doc}`guide/interface`, which `docs/conf.py` writes
at every build from each checkpoint's description (`display_name`,
`parameters`, `size_bytes`, `license_name`, `gpu`, `cpu` and the size that
starts its `size_note`) and from the class's `method_note`, so those tables
are never edited by hand.

## What else a backend needs

The table lists every other piece a new backend needs, where it goes, and
which test fails until it is there.
`tests/lazy/test_backend_completeness.py` checks the registered backends for
all of them at once and lists what each one still lacks, so it is the place to
start.

| What | Where | Checked by |
| ---- | ----- | ---------- |
| A pinned checkpoint, with a full commit hash, for every version | `CHECKPOINTS` and `DEFAULT_VERSIONS` in `src/lazy/models/_hub.py` | `register`, `test_registry.py` |
| A pinned recipe for every version | the backend's `recipes` | `register` |
| A pip extra, also named in the `all` extra, that requires the locked release of the upstream package and caps below its next minor release | `[project.optional-dependencies]` in `pyproject.toml` | `test_backend_completeness.py`, `test_packaging.py` |
| The upstream package among the optional modules mypy may miss | `[[tool.mypy.overrides]]` in `pyproject.toml` | mypy, without the extras installed |
| A description of every checkpoint for the docs' tables | the fields above, in `CHECKPOINTS` in `src/lazy/models/_hub.py` | `test_backend_completeness.py` |
| A one-sentence account of the method for the docs' tables | the backend's `method_note` | `test_backend_completeness.py` |
| A model page, in the models toctree | `docs/models/<name>.md`, `docs/models/index.md` | `test_backend_completeness.py` |
| Golden densities, their settings and tolerances | `tests/lazy/golden_data.py`, `tests/lazy/golden/<name>.npz` (written by `tests/lazy/record_golden.py <name>`), `RTOL` and `ATOL` in `tests/lazy/test_golden.py` | `test_backend_completeness.py`, `test_golden.py` |
| Small CPU settings for the checkpoint tests | `tests/lazy/backend_settings.py` | `test_backend_completeness.py`, `test_conformance_backends.py` |
| A fake upstream, with `install` and `SETTINGS` | `tests/lazy/fakes/<name>.py` | `test_backend_completeness.py`, `test_conformance.py`, `test_bagging.py` |
| A real-weights entry in the shared-network test | `_REAL` in `tests/lazy/test_weights_cache.py` | `test_backend_completeness.py` |
| A checkpoint run on an Apple silicon Mac, where MPS agrees with the CPU, and a row in its table | `docs/guide/hardware.md` | `test_golden.py` on a Mac or in the Apple-GPU workflow, review |
| A row in the hand-written model list | `docs/installation.md` | review |
| The quantile method the model expects, if not numpy's `"linear"` | the backend's `quantile_method`, and its `_import_backend` for upstream's quantile steps | review, `test_compat.py` |
| A line in the changelog | `CHANGELOG.md`, under `[Unreleased]` | review |

The fake replaces what the backend needs from outside the package (the
upstream model, its network, the checkpoint download) with stand-ins whose
answers depend on each query and its member's context alone, so that the
behavioral conformance tests in `tests/lazy/test_conformance.py` (seeds,
chunking, the cache, transforms, bagging, pickling) run the backend's own code
in the default suite, on a CPU and in seconds; `tests/lazy/fakes/__init__.py`
describes what a fake provides, and the existing ones are the models to
follow. A fake that needs the upstream package skips without it, so these
tests run in CI's `backends` job, which installs every backend's package on a
CPU, and skip in the lighter jobs.

The golden file is recorded once, on a CPU at four torch threads
(`golden_data.THREADS`), and regenerated only for a change
that is meant to move the densities and that the maintainers have approved,
since it is the guard on the published numbers. Where a backend's densities
differ between processors, as TabPFN's do, record it on a GitHub
runner with the checkpoint workflow's `record` input (see the contributing
guide), so that CI can check it. The tests that load a checkpoint run
only with `LAZY_RUN_CHECKPOINT_TESTS=1`, so a new backend is finished when
both the default suite and that run pass, on a CUDA machine and on a Mac.

## When a dependency's release breaks a backend

lazy runs every backend in one environment, so a user can switch models
without a new one. When a new release of a shared dependency, such as
scikit-learn, breaks an upstream package that has no fixed release yet, lazy
patches the break in `src/lazy/_compat.py` rather than capping the
dependency. A patch checks for the break itself (a missing name, an earlier
signature), never a version number, so that it does nothing where the break
is absent. Its test in `tests/lazy/test_compat.py` shows that the outputs are
as before, and its docstring names the upstream issue. Remove the patch once
lazy requires the upstream release with the fix.

A quantile transform is the one case where a release changes outputs and not
only imports: scikit-learn 1.10 computes quantiles by numpy's
`"averaged_inverted_cdf"` method, where earlier releases took `"linear"`. A
backend sets `quantile_method` to the method its model was trained with;
every model so far expects `"linear"`. lazy's own quantile transforms take
it. Where the model's own steps fit a subclass of scikit-learn's
`QuantileTransformer`, the backend's `_import_backend` passes the class to
`lazy._compat.use_quantile_method`, as TabPFN's does for its
`AdaptiveQuantileTransformer`. A subclass that computes its own quantiles,
as LimiX's does, needs nothing.

## A backend in its own package

A backend can live in a package of its own, which lazy finds when it is
imported. Its class meets the same contract, with three differences: it
declares its own checkpoints, its package names it in an entry point, and
its tests use the checks that {mod}`lazy.testing` exports. Nothing in the
table above applies to it, since that table lists what lazy's repository
needs.

The class declares its pinned weights in `checkpoints`, one
{class}`~lazy.models.Checkpoint` per version, and the version it loads by
default in `default_version`. It leaves `extra` empty, so a missing upstream
package raises an `ImportError` that says to install it:

```python
import lazy


class MyModelHistogram(lazy.models.ContextEnsembleEstimator):
    backend = "mymodel"
    display_name = "MyModel"
    upstream_package = "mymodel"
    checkpoints = (
        lazy.Checkpoint(
            backend="mymodel",
            version="v1",
            repo_id="org/mymodel",
            package="mymodel",
            commercial_use=False,
            revision="0123456789abcdef0123456789abcdef01234567",
            license_note="Non-commercial research use only.",
        ),
    )
    default_version = "v1"
    recipes = {"v1": {"softmax_temperature": 0.9, "n_buckets": 1000}}
    # ...the rest as in the skeleton above.
```

A model that predicts quantiles mixes in {class}`lazy.models.QuantileHead`,
as lazy's own quantile backends do; its docstring says what the backend then
implements, with {func}`lazy.models.quantile_levels` and
{func}`lazy.models.target_scaling`.

The package names the class, under its backend name, in the entry point
group `lazy_tfm.backends` of its `pyproject.toml`:

```toml
[project.entry-points."lazy_tfm.backends"]
mymodel = "lazy_mymodel:MyModelHistogram"
```

Once the package is installed, `import lazy` registers the backend, so
`lazy.LazyModel("mymodel")`, {func}`lazy.list_estimators` and
{func}`lazy.get_checkpoint` know it. A package that fails to import or to
register, or that takes a name already registered, is left out with a
{class}`~lazy.LazyWarning` that says why, so that it cannot stop `import
lazy`. No package can take the name of one of lazy's own backends. In a
script or a notebook, {func}`lazy.models.register` registers a class without
a package:

```python
lazy.models.register("mymodel", MyModelHistogram)
```

The `plugin` entry of the model's `provenance_` names what registered it: the
package and its version, such as `"lazy-mymodel 1.0"`, or the module of a
class passed to `register`. It is `None` for lazy's own backends.

{mod}`lazy.testing` holds the checks that lazy runs on its own backends with
their real weights: the registration and scikit-learn's rules for a
constructor, the common API, the uniform features (the cache, chunking,
bagging, the transforms, missing values) and, for a backend with a
differentiable forward pass, gradients through {func}`lazy.interp.explain`
and its reading of a missing value. A backend without that pass skips the
last three. In the package's tests:

```python
import pytest

from lazy import testing

CHECKS = testing.backend_checks("mymodel", n_estimators=2)


@pytest.mark.parametrize("check", CHECKS.values(), ids=CHECKS.keys())
def test_mymodel_meets_the_contract(check):
    check()
```

Until lazy-tfm 1.0, a minor release may change the backend contract, as the
changelog states, so the package requires lazy-tfm below its next minor
release, such as `lazy-tfm>=0.7,<0.8`.
