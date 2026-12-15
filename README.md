<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/biprateep/lazy-tfm/main/docs/_static/lazy-logo-white.svg">
    <img src="https://raw.githubusercontent.com/biprateep/lazy-tfm/main/docs/_static/lazy-logo.svg" alt="LAZY" width="440">
  </picture>
</h1>

**LAZY: Lazy but Accurate Z\* for Yinz** gives full conditional distributions
of a continuous target from pretrained tabular foundation models.

\*Where Z is whatever you want to predict from tabular features, such as a
redshift, a metallicity, a mass or a yield.

[![PyPI](https://img.shields.io/pypi/v/lazy-tfm)](https://pypi.org/project/lazy-tfm/)
[![Python](https://img.shields.io/pypi/pyversions/lazy-tfm)](https://pypi.org/project/lazy-tfm/)
[![Unit test and code coverage](https://github.com/biprateep/lazy-tfm/actions/workflows/testing-and-coverage.yml/badge.svg)](https://github.com/biprateep/lazy-tfm/actions/workflows/testing-and-coverage.yml)
[![Documentation](https://readthedocs.org/projects/lazy-tfm/badge/?version=latest)](https://lazy-tfm.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/biprateep/lazy-tfm/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23751881.svg)](https://doi.org/10.5281/zenodo.23751881)

LAZY is scikit-learn for tabular foundation models (TFMs). It puts several
pretrained TFMs behind one scikit-learn API, with the same parameters and
defaults for each. Every model returns a full predictive distribution for
each row, not only a point estimate.

The models are pretrained and never fine-tuned. `fit` stores the labeled rows
as *context*, and each prediction is one forward pass over them. There is no
training loop, no hyperparameter search and no retraining per dataset. This
is the sense in which the package is lazy.

## Quick start

```console
pip install 'lazy-tfm[tabpfn]'
```

```python
import lazy
from lazy import datasets, interp

X_train, X_test, y_train, y_test = datasets.load_dataset(
    "chirp", split=True, return_X_y=True, random_state=0
)

# v3.5-fast runs on a CPU; LazyModel("tabpfn") gives the default, v3.5.
model = lazy.LazyModel("tabpfn", version="v3.5-fast")
model.fit(X_train, y_train)  # stores the context; nothing trains

pdfs = model.predict_proba(X_test)  # a density for each row, on model.grid
low, median, high = model.predict_quantiles(X_test, [0.16, 0.5, 0.84]).T
y_mean = model.predict(X_test, method="mean")
model.score(X_test, y_test)  # the negative CDE loss: higher is better

explanation = interp.explain(model, X_test, y_test, X_train, y_train)
explanation.importance()  # how much each feature improves the prediction
```

The first run downloads the model's weights, about 0.33 GB. `predict_proba`
returns densities on a grid of the target, not class probabilities.

## What is in the package

- **Models.** Six backends, each with pinned checkpoints and a pinned
  recipe for every version. `LazyModel(name)` picks one by name.
- **Distributions.** Each model returns its native distribution
  (`predict_distribution`). `predict_quantiles`, `predict_interval`,
  `predict_cdf` and `predict_pit` come from it, and `predict_proba` gives its
  density on a grid.
- **scikit-learn.** Models work in a `Pipeline`, with `clone`,
  `cross_val_score` and the search objects. `LazyPipeline` keeps the density
  methods of the model at its end.
- **Ensembles.** `LazyEnsembleModel` fits several models on one context and
  pools their distributions.
- **Encoders.** `lazy.Tabularizer` turns columns of images, texts or time
  series into table columns, through frozen pretrained networks or classical
  encoders that need no download. `lazy.encoders.Network` makes an encoder of
  any torch module.
- **Reducers.** The `Tabularizer` reduces the embeddings and the other
  columns together, by PCA by default. An adaptive reducer
  (`reducer="mlp"` or `lazy.encoders.AdaptiveReducer`) is a small network
  that trains through the frozen model instead. It is opt-in.
- **Augmentations.** `lazy.augment` holds views of the data, such as a
  rotated image or a window of a time series. An ensemble of seeded pipelines averages
  over them.
- **Interpretability.** `lazy.interp.explain` attributes a score of each
  predicted distribution to the features, by Shapley values, leave one
  covariate out, permutation, gradients or integrated gradients.
  `lazy.interp.explain_context` attributes it to the context rows.
- **Datasets.** `lazy.datasets.load_dataset` loads regression benchmarks:
  OpenML datasets, the regression tasks of TabArena and OpenML-CTR23 with
  their splits, MulTaBench, the DC1 photometric-redshift catalog, PLAsTiCC,
  and generated data.

### Models

| Model | `LazyModel(...)` | Versions (default first) | Native output | Extra |
| ----- | ---------------- | ------------------------ | ------------- | ----- |
| TabPFN | `"tabpfn"` | v3.5, v3.5-fast, v3, v2.6, v2.5, v2 | bucket masses | `tabpfn` |
| TabICLv2 | `"tabicl"` | v2 | quantiles | `tabicl` |
| TabFM | `"tabfm"` | v1.0, v1.1 | a histogram, from a hierarchy of classifiers | `tabfm` |
| LimiX-2 | `"limix"` | v2 | bucket masses | `limix` |
| Kumo Tabular | `"kumo"` | v1-large, v1-medium, v1-small | quantiles | `kumo` |
| Causilo | `"causilo"` | v1.5, v1.0 | quantiles | `causilo` |

`LazyModel()` with no name gives TabPFN v3.5. TabICLv2 is the model to use
without a GPU. The weights carry their own licenses, and several are
non-commercial. The [models page](https://lazy-tfm.readthedocs.io/en/latest/models/index.html)
gives each checkpoint's size, license and hardware. `lazy models` lists the
checkpoints from the command line.

## Installation

LAZY needs Python 3.12 or newer. The core package has no deep-learning
dependencies. Each backend, and the pretrained encoders, is an optional extra:

```console
pip install lazy-tfm                # the grid, metrics, plots and datasets
pip install 'lazy-tfm[tabicl]'      # one backend
pip install 'lazy-tfm[encoders]'    # the pretrained encoders of images, text and time series
pip install 'lazy-tfm[all]'         # every backend and extra, but tirex
```

PyPI cannot install everything that TabFM and LimiX-2 need, so
`lazy setup` completes them after their extras. The [installation page](https://lazy-tfm.readthedocs.io/en/latest/installation.html)
lists every extra and explains each backend's needs.

The package is installed as `lazy-tfm` and imported as `lazy`.

## Documentation

The documentation is at [lazy-tfm.readthedocs.io](https://lazy-tfm.readthedocs.io):

- [User guide](https://lazy-tfm.readthedocs.io/en/latest/guide/index.html):
  how the models work, how to choose one, and what to expect of them.
- [Tutorials](https://lazy-tfm.readthedocs.io/en/latest/tutorials/index.html):
  worked examples, each of which opens in Colab.
- [Supported models](https://lazy-tfm.readthedocs.io/en/latest/models/index.html):
  each model's checkpoints, defaults and limits.
- [Encoders](https://lazy-tfm.readthedocs.io/en/latest/guide/encoders.html),
  [adaptive reducer](https://lazy-tfm.readthedocs.io/en/latest/guide/adapter.html)
  and [interpretability](https://lazy-tfm.readthedocs.io/en/latest/guide/interpretability.html).
- [API reference](https://lazy-tfm.readthedocs.io/en/latest/autoapi/lazy/index.html).
- [Contributing](https://lazy-tfm.readthedocs.io/en/latest/contributing.html),
  including how to add a backend or an encoder.

The changes in each release are in
[CHANGELOG.md](https://github.com/biprateep/lazy-tfm/blob/main/CHANGELOG.md).

## Citing

If LAZY is useful in your work, please cite it and the models you used. The
[citing page](https://lazy-tfm.readthedocs.io/en/latest/citing.html) gives
the BibTeX entry. LAZY is MIT-licensed.
