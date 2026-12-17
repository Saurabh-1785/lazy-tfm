# Installation

`lazy-tfm` needs Python 3.12 or newer. The core package has no deep-learning
dependencies, and each foundation-model backend is installed as an optional
extra:

```console
pip install lazy-tfm              # the grid, metrics, plots and datasets
pip install 'lazy-tfm[tabpfn]'    # + the TabPFN backend (v2 to v3.5)
pip install 'lazy-tfm[tabicl]'    # + the TabICLv2 backend
pip install 'lazy-tfm[tabfm]'     # + the TabFM backend
pip install 'lazy-tfm[limix]'     # + the LimiX-2 backend's dependencies
pip install 'lazy-tfm[kumo]'      # + the Kumo Tabular backend's dependencies
pip install 'lazy-tfm[causilo]'   # + the Causilo backend
pip install 'lazy-tfm[encoders]'  # + the pretrained encoders of images, spectra, text and time series
pip install 'lazy-tfm[tirex]'     # + the encoders and TiRex, whose package's licence restricts commercial use
pip install 'lazy-tfm[multabench]' # + MulTaBench's datasets of text and images
pip install 'lazy-tfm[qp]'        # + qp interoperability (to_qp / from_qp, for RAIL)
pip install 'lazy-tfm[all]'       # + everything above but tirex
```

With [uv](https://docs.astral.sh/uv/), use `uv add 'lazy-tfm[tabpfn]'` in a
project or `uv pip install` in an environment. The wheel is pure Python, so it
installs the same way on Linux, macOS and Windows.

:::{note}
The package is installed as `lazy-tfm` and imported as `lazy`. An unrelated
PyPI package, [`lazy`](https://pypi.org/project/lazy/), also installs a
top-level `lazy`, and the one installed last overwrites the files of the
other, so keep it out of the environment. If both were installed, run
`pip uninstall lazy lazy-tfm` and then `pip install lazy-tfm`.
:::

## PyTorch and GPUs

The backends run on PyTorch, which the extras pull in. The default PyTorch
wheel from PyPI suits most Linux machines with an NVIDIA GPU. However, make sure to check the compatibility of the PyTorch version with your system before installing.

The `encoders` extra installs torchvision too, which transformers' image
networks import. Each torchvision release is built for one torch release:

| torch | torchvision |
| ----- | ----------- |
| 2.9.1 | 0.24.1 |
| 2.10 | 0.25 |
| 2.14 | 0.29 |

A torchvision built for another torch cannot load its C++ operators, and
`lazy.image.Pretrained` then raises an `ImportError` that names both
versions. Install the two as a pair: if you install torch from another
index, such as PyTorch's own for a CUDA version, install torchvision from
it in the same command. torchvision 0.29.1 and 0.29.2 declare
`torch>=2.14.0` rather than one release, so an installer may pair them
with a later torch; until a torchvision is published for that torch,
requiring `torch<2.15` in your own environment keeps the pair.

Every model chooses its device when it is fitted (`device="auto"` selects
CUDA if it is available, then an Apple silicon GPU (`"mps"`), and the CPU
otherwise), and passing `device="cuda"` explicitly on a machine without CUDA
raises an error. On a Mac, PyTorch's wheel from PyPI already supports the
Apple GPU; {doc}`guide/hardware` states what runs there and on AMD GPUs.

## Specific backend installation notes

PyPI cannot install everything two of the backends need. After installing
their extras, `lazy setup` completes them, and is safe to run again:

```console
lazy setup
```

- **TabFM.** The extra installs TabFM's PyPI release, which has no KV-cache
  API. `lazy setup`
  replaces it with the repository build, at the commit `lazy` was validated
  on. Without it, `fit` warns with a `TabFMPerformanceWarning`. When the
  environment is a uv project's own (its `.venv`), `uv sync` would put the
  release back, so add the build to the project instead, in the same command
  as `lazy-tfm`; `lazy setup` is then not needed for TabFM:

  ```console
  uv add 'lazy-tfm[tabfm]' 'tabfm[pytorch] @ git+https://github.com/google-research/tabfm@dc64ff2caf6c01685fb94fee0e10175615c74628'
  ```

  In the environment of a uv project that already has `lazy-tfm`,
  `lazy setup` prints the `uv add` command to run rather than installing a
  build `uv sync` would undo, and it exits with an error until the command
  is run. In any other environment, including one used from inside a uv
  project's directory, it installs the build.
- **LimiX-2.** `lazy` downloads the code of LimiX (~10 MB) at the
  validated commit on first use, into its cache, without installing it.
  `lazy setup` or `lazy.download_checkpoint("limix")` does this ahead of
  time, for a machine without a network (see
  {doc}`guide/clusters`). `lazy` checks the cached code against a hash of
  that commit before running it. To use your own checkout instead, set
  `LAZY_LIMIX_SRC` to it; `lazy` runs a checkout as it is. On a CUDA
  device, LimiX needs `triton`, which PyTorch installs on Linux only; on a
  CPU it runs on Linux, macOS and Windows.
- **Kumo Tabular.** The extra installs NVIDIA's `structured-data-models`
  package from PyPI; see {doc}`models/kumo`.
- **Causilo.** The extra installs Nums AI's `causilo` package from PyPI.
  LAZY fetches the weights from the pinned revisions itself; see
  {doc}`models/causilo`.

## Listing and downloading checkpoints

`lazy models` lists every pinned checkpoint, marks each backend's default
version, and says whether the weights are in the local cache. It uses no
network. `lazy download` fetches the weights of the checkpoints named, as
{func}`lazy.download_checkpoint` does, and prints any license notice. It exits
with status 2, and downloads nothing, when a name or version is unknown:

```console
lazy models
lazy download tabpfn:v2.5 tabicl
```

TabPFN v2 to v3, TabICL, Causilo and Kumo Tabular classify with separate
weights of their own, pinned with `:classifier` keys (`tabpfn:v2:classifier`,
`tabpfn:v2.5:classifier`, `tabpfn:v2.6:classifier`, `tabpfn:v3:classifier`,
`tabicl:v2:classifier`, `causilo:v1.0:classifier`, `causilo:v1.5:classifier`,
`kumo:v1-small:classifier`, `kumo:v1-medium:classifier`,
`kumo:v1-large:classifier`), which `lazy models` lists right after each
version. `lazy download <name>` fetches both the regressor's and classifier's
weights together so a compute node with no network can run either task; in
Python, call {func}`lazy.download_checkpoint` with both keys if both tasks are
needed. TabPFN v3.5 and v3.5-fast, TabFM and LimiX-2 classify with the same
checkpoint file they use for regression.

## Installation from source

```console
git clone https://github.com/biprateep/lazy-tfm
cd lazy-tfm
uv sync --extra all
```

This installs the package in editable mode with every dependency pinned by
`uv.lock`, including the repository build of TabFM. See {doc}`contributing`
for the development workflow.
