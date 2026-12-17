# Warnings

LAZY's own warnings are subclasses of {class}`lazy.LazyWarning`, which is a
`UserWarning`. Each points at the first line outside LAZY's code that led to
it: the caller's line, or a line of scikit-learn when a scikit-learn tool
calls the model. `ImportNameWarning`, issued during the import, is the
exception. Deprecations are `FutureWarning`s, and each names
the version in which the deprecated behavior ends.

## LAZY's warning classes

Every class below can be imported from `lazy`.

| Class | Base | Issued when |
| ----- | ---- | ----------- |
| {class}`~lazy.LazyWarning` | `UserWarning` | A `bag_size` gives each member fewer than 10 context rows. Prediction features have column names and the fit's did not, or the reverse, so the columns are used by position. TabFM's context targets lie outside the range of its `y_grid` and are clipped to its ends. A cached benchmark file has the wrong size and is fetched again. {func}`~lazy.plotting.style.verify_style` finds that the serif font fell back to DejaVu. {func}`~lazy.interp.explain` would fit the model more than 2,048 times. A gradient method of {mod}`lazy.interp` stops at a barrier, a step that the gradient cannot cross (see [How far a gradient reaches](interpretability.md#how-far-a-gradient-reaches)). {func}`~lazy.interp.explain`'s gradient methods smooth the ranks of a model that ranks its inputs, such as TabPFN v3.5, and one value fills at least a tenth of the context rows of a column of the model's input. {func}`~lazy.interp.explain_context`'s gradient goes through such a model's exact ranks, and misses what they carry. A {class}`~lazy.Tabularizer`'s sources span fewer directions in the context than `n_columns`, as it has too few rows or a source's columns are linearly dependent, so it keeps fewer columns. A {class}`~lazy.Tabularizer` skips a non-numeric column of the table that has no non-missing value in `fit`, giving it zero encoded columns. Under `"pls"`, a source keeps no column, as no direction of it predicts the target in cross-validation by more than one standard error or it has fewer than 20 rows; if it keeps no column of any source it reduces, those sources are reduced by PCA instead. A source of `"corr"` is fitted without targets, so it is reduced by PCA instead. No step of an adaptive reducer has a finite validation loss, so the reducer keeps the default reduction, or, for a module, stays as it started. The default reduction of `reducer="mlp"` cannot be fitted again on the rows that are not validation queries, as when they hold a single item of a column, so the network is not trained and the default is kept. A `transform` of {class}`lazy.time.Pretrained` or {class}`lazy.text.Pretrained` cuts some items to the part its network reads, a series' last values or a text's first tokens (see [Pretrained encoders](encoders.md#pretrained-encoders)). A `transform` of {class}`lazy.image.Pretrained` at `bands="auto"` has images with neither 1 nor 3 bands, and embeds each of their bands alone (see [Images that are not RGB](encoders.md#images-that-are-not-rgb)). A `transform` of {class}`lazy.encoders.Network` at `missing="interpolate"` gives a row of `NaN` to series with a channel of no finite value, as missing items (see [Your own network](encoders.md#your-own-network)). |
| {class}`ContextSizeWarning <lazy.models.ContextSizeWarning>` | `LazyWarning` | At `fit`, a member's context is larger than the model handles well: 20,000 rows for LimiX-2 and 60,000 for Kumo Tabular (see {doc}`scaling`). |
| {class}`PerformanceWarning <lazy.models.PerformanceWarning>` | `LazyWarning` | At `fit`, `device="auto"` finds no GPU for a model that is slow on a CPU, or finds a GPU that the model cannot use with its settings and runs it on the CPU, such as TabPFN's `kv_cache="fp8"` on an Apple GPU (see {doc}`hardware`). LimiX-2 predicts its members without their key/value caches, because the caches do not all fit within 0.6 of the memory the process may still allocate or the checkpoint does not support them. On a CUDA GPU with memory of its own, at `fit` or `predict`, TabICL's key/value caches alone take more than 0.6 of the memory the process may still allocate, or a member's column embeddings do not fit beside them and wait in host memory; TabICL's plan leaves its chunks less room than upstream's smallest chunk needs; a chunk of a TabICL stage ran out of GPU memory, and upstream ran the stage again in smaller chunks (see {doc}`../models/tabicl`). |
| {class}`~lazy.models.tabfm.TabFMPerformanceWarning` | `PerformanceWarning` | At `fit`, the installed `tabfm` lacks the API of TabFM's streaming path, so every chunk of queries processes the context again (see {doc}`../installation`). `kv_cache=False` asks for that path and silences it. |
| {class}`GridCoverageWarning <lazy.models.GridCoverageWarning>` | `LazyWarning` | On the native grid of an unbagged TabICL, Kumo Tabular or Causilo model, rows put more than 1% of their probability outside the grid, and their densities are renormalized. A wider `y_grid` avoids it (see {doc}`limits`). |
| {class}`~lazy.models.ensemble.EnsembleSizeWarning` | `LazyWarning` | At `fit`, a pool of two or more members gets fewer than 3,000 context rows (see {doc}`ensembles`). |
| {class}`LicenseWarning <lazy.models.LicenseWarning>` | `LazyWarning` | Before LAZY first downloads the weights of a model or of an encoder's network. It names their license, which using them accepts, and the model's page, which lists the works to cite as well as LAZY. |
| {class}`LimiXSourceWarning <lazy.models.LimiXSourceWarning>` | `LazyWarning` | LimiX's source is not at the commit that LAZY was validated on, or `LAZY_LIMIX_SRC` names another source than the one the process loaded. |
| {class}`~lazy.ImportNameWarning` | `LazyWarning` | At `import lazy`, the unrelated PyPI package `lazy` is installed in the same environment, and the two overwrite each other's files. |

LAZY also issues warnings of other classes:

| Class | Issued when |
| ----- | ----------- |
| `FutureWarning` | A deprecated name, argument or input is used. `method=`, `point=` or `normalization=` is left out where its default changes in 0.8.0: the point estimate from `"mode"` to `"median"`, and a `Grid`'s normalization from `"trapezoid"` to `"histogram"`. |
| `RuntimeWarning` | A cached checkpoint, loaded with downloads disabled, cannot be confirmed complete. The embedding cache of an encoder cannot be written, so the embeddings are computed without it. {func}`~lazy.models.tabpfn.bucket_masses` gets no regressor and some float32 bucket borders coincide. |
| {class}`sklearn.exceptions.DataConversionWarning` | The target has shape `(n_samples, 1)` and is flattened, as in scikit-learn. |

The upstream packages issue warnings of their own, which LAZY does not
filter.

## Filtering warnings

{func}`warnings.filterwarnings` selects warnings by class, and a filter on a
class also selects its subclasses:

```python
import warnings

import lazy

# One class.
warnings.filterwarnings("ignore", category=lazy.LicenseWarning)

# PerformanceWarning, and TabFMPerformanceWarning with it.
warnings.filterwarnings("ignore", category=lazy.PerformanceWarning)

# Every warning class of LAZY's own, but not FutureWarning or RuntimeWarning.
warnings.filterwarnings("ignore", category=lazy.LazyWarning)

# Raise an error instead, for example in a test suite.
warnings.filterwarnings("error", category=lazy.ContextSizeWarning)
```

To filter warnings in one block of code only, put the filter inside
{class}`warnings.catch_warnings`. `ImportNameWarning` is issued during
`import lazy`, so its filter must come before the import, and select the
warning by its message:

```python
warnings.filterwarnings("ignore", message="The PyPI package 'lazy'")
import lazy
```
