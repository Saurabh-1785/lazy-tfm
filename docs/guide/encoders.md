# Encoders

A model takes a table of numbers. An *encoder* turns a column of items that
are not numbers (time series, spectra, images, texts) into numeric columns, one row
per item, which the model takes as features. {class}`lazy.Tabularizer` puts
the encoders in front of the model: it names the encoder of each column of
items, and reduces the embeddings and the other columns, which must be
numeric, together.

```python
import lazy

tab = lazy.Tabularizer({"light_curve": "time", "notes": "text"})
model = lazy.make_pipeline(tab, lazy.LazyModel())
model.fit(table, y)
low, median, high = model.predict_quantiles(new_table, [0.16, 0.5, 0.84]).T
```

An encoder is frozen: an item's row does not depend on the items that the
encoder was fitted on, and `fit` only checks its input, unless a parameter
asks otherwise, as `stretch="context"` of {class}`lazy.image.Pretrained` does.
A missing item gets a row of `NaN`, which the models read as missing features.
An item is missing if it is `None`, `NaN` or `pd.NA`, or an array, list or
tuple of any shape that is empty or has no finite value, such as a time series
or an image of `NaN`. An item with some finite values follows its encoder's
rules: a series reads its gaps ({class}`lazy.encoders.Network` fills them
by interpolation), and an image with a `NaN` pixel is refused. A string, even
an empty one, is a text.

An encoder that scales an item by the item's own statistics gives that scale
as columns of its own, so that the model still reads what the scaling
removes: {class}`lazy.time.Pretrained`, {class}`lazy.spectrum.Pretrained` and
{class}`lazy.time.PowerSpectrum` give a series' or spectrum's `mean` and `scale`,
{class}`lazy.image.Pretrained` the bounds of the stretch of an image ([Images that are not
8-bit](#images-that-are-not-8-bit)), and {class}`lazy.text.Hashing` the
`norm` of a text's n-grams. A network's own normalization of its output,
such as the unit length of a text network's embedding, is part of the
embedding as its authors define it, and stays.
{func}`lazy.encoders.list_encoders` lists the encoders by name, and
{func}`lazy.encoders.get_encoder` builds one from its name.

Each modality has a *pretrained* encoder, a frozen network whose weights are
pinned to a commit on the Hugging Face Hub, and *classical* encoders, fixed
computations with no weights and no download. A modality's name picks its
pretrained encoder, as `LazyModel()` picks TabPFN.

| Name | Class | Columns |
| ---- | ----- | ------- |
| `"text_pretrained"` (`"text"`) | {class}`lazy.text.Pretrained` | by `model` |
| `"image_pretrained"` (`"image"`) | {class}`lazy.image.Pretrained` | by `model` and `layer`, and 6 at `stretch="item"` |
| `"spectrum_pretrained"` (`"spectrum"`) | {class}`lazy.spectrum.Pretrained` | by `model` and `pooling` (1026) |
| `"time_pretrained"` (`"time"`) | {class}`lazy.time.Pretrained` | by `model` and `pooling` |
| `"spectrum_statistics"` | {class}`lazy.spectrum.Statistics` | `13 + 2 * n_bins + 3 * (n_peaks + n_troughs)` (60) |
| `"time_statistics"` | {class}`lazy.time.Statistics` | 13 |
| `"time_power_spectrum"` | {class}`lazy.time.PowerSpectrum` | `n_octaves + 3` (11) |
| `"image_statistics"` | {class}`lazy.image.Statistics` | `8 * n_channels` (24 for RGB) |
| `"image_pixels"` | {class}`lazy.image.Pixels` | `size**2 * n_channels` (192 for RGB) |
| `"text_statistics"` | {class}`lazy.text.Statistics` | 8 |
| `"text_hashing"` | {class}`lazy.text.Hashing` | `n_features + 1` (129) |

The count in parentheses is that of the default parameters. An image whose
bands are not read as RGB multiplies the network's columns by its number of
bands ([Images that are not RGB](#images-that-are-not-rgb)). The models read
at most a few hundred features well ({doc}`limits`), so keep the total small.

## Pretrained encoders

The pretrained encoders need the `encoders` extra, which installs PyTorch,
Hugging Face `transformers`, `safetensors`, `chronos-forecasting`, `timm` and
`timesfm`:

```console
pip install 'lazy-tfm[encoders]'
```

TiRex needs the `tirex` extra as well, which adds `tirex-ts`. Its code, not
only its weights, is under the NXAI Community License, so neither `encoders`
nor `all` installs it:

```console
pip install 'lazy-tfm[tirex]'
```

Each modality's pretrained encoder runs one of several frozen networks, which
its `model` parameter names, as a backend's `version` does:

```python
lazy.text.Pretrained()  # e5-small-v2
lazy.text.Pretrained(model="gte-modernbert-base")  # a larger network
lazy.image.Pretrained()  # clip-vit-base-patch16, framing="crop"
lazy.Tabularizer(
    {"cutout": lazy.image.Pretrained(model="dinov2-with-registers-small")}
)
```

Each network's weights are pinned to a commit on the Hugging Face Hub
({data}`lazy.encoders.CHECKPOINTS`), and its recipe (pooling, prompt, context)
is pinned in the encoder's class. Installing `lazy` downloads no weights. An
encoder downloads its network on first use, with a {class}`~lazy.LicenseWarning`
that names the network and its licence, and loads it once per process.
{func}`lazy.download_checkpoint` fetches one ahead of time, as for a model, by
modality and network: `lazy.download_checkpoint("text")` for the default,
`lazy.download_checkpoint("image:dinov2-large")` for another. So does the
command `lazy download text image:dinov2-large`, and `lazy models` lists them
all. Every network runs on a CPU, and takes `device` as the models do.

Each network's weights carry their own licence, which the table below names.
As with the models, some licences restrict commercial use: TimesFM-3.0's is
non-commercial, and TiRex's requires a commercial licence from NXAI for a
commercial product of a company with an annual revenue above €100 million.
The first download of such a network asks you to read its licence before use.
The default network of each modality allows commercial use.

```{include} _encoders.md
```

A row depends on its own item alone, up to float rounding: a batch pads its
items to one shape, and the items are batched in order of length. A batch of
texts whose padded tokens would exceed `max_batch_tokens` (4,096 by default for
`Qwen3-Embedding-0.6B` to fit 16 GB GPUs, and 32,768 for all other networks;
pass a positive integer explicitly to override it) is split into passes, so
that a few long texts do not exhaust a GPU's memory. The pretrained encoders
cache their embeddings by default (see [The cache](#the-cache)).

A network of time series or of text reads a bounded part of each item: a
series' last values, from 512 for Chronos-T5 to 16,384 for TimesFM-2.5, or
a text's first tokens, from 256 for all-MiniLM-L6-v2 to 8,192 for
GTE-ModernBERT-base and Qwen3-Embedding-0.6B. An item longer than that is
cut, and its embedding, the mean and the scale of a series included, is of
the part read. Each `transform` that cuts an item, served by the cache or
not, issues one {class}`~lazy.LazyWarning`, which counts the items cut and
gives the largest share of one that is dropped. The part dropped gets no
attribution in {mod}`lazy.interp`: its gradient is 0 because the network
does not read it, not because it does not matter. To read each item whole,
resample or bin the series, or shorten the texts, to fit, or choose a
network with a longer context. To count a text's tokens, the encoder loads a
tokenizer of its own, even when the cache serves every embedding, but never
the network: it fetches only the tokenizer's files if they are not cached.
If it cannot load the tokenizer, such as offline without those files, it
returns the embeddings with a warning that it could not count the tokens.

### How the networks were chosen

The networks were chosen from published evaluations of frozen embeddings as
features, and of embeddings fed to tabular foundation models (TFMs). The
default network of images was then measured in LAZY's own pipeline, which
predicts a distribution, on the MulTaBench benchmark; those of spectra, text
and time series are not yet measured there.

- **Text.** On tables, a text encoder's rank on the MTEB leaderboard predicts
  its value poorly: on MulTaBench text regression and on STRABLE, TF-IDF
  features match or beat sentence encoders. The default, E5-small-v2, is the
  text encoder of MulTaBench and of the TabPFN-3.5 report, so results compare
  directly with theirs. BGE-small-en-v1.5 scores higher on MTEB at the same
  size, and GTE-ModernBERT-base is the strongest MTEB model near 150 million
  parameters and reads 8,192 tokens. Qwen3-Embedding-0.6B scores 70.70 on
  MTEB English v2 and 64.33 on MTEB multilingual (the mean over tasks, as its
  card reports), the highest of the models under a billion parameters that
  its card compares. It reads 8,192 tokens, with no instruction, as its card
  embeds a document: an instruction names a task, which an encoder of a
  column does not know.
- **Images.** The default, CLIP ViT-B/16 at `framing="crop"`, gave a lower
  CRPS than DINOv2-small with registers, also at `"crop"`, on each of the four
  tables of images of MulTaBench it was compared on. The setup: MulTaBench's
  split `10k`, fold 0, at most 5,000 training and 2,000 test rows; TabPFN v3.5
  and TabICL v2 at their defaults; the embeddings reduced by PCA to 120
  columns; seeds 42, 43 and 44; an RTX 5080 GPU. The mean change in CRPS,
  paired by seed:

  | Table | Encoder of its text | TabPFN | TabICL |
  | ----- | ------------------- | -----: | -----: |
  | amazon_bestseller | no text | -18.5% | -19.0% |
  | mango_mass | no text | -15.2% | -12.6% |
  | letterboxd_movies | E5-small-v2 | -5.1% | -5.5% |
  | painting_price | E5-small-v2 | -3.7% | -3.4% |

  CLIP's CRPS was the lower for each of the 24 pairs of table, model and seed,
  by 2.5% to 19.1%. These tables hold photographs, posters and paintings; no
  astronomical images were measured. CLIP has 86 million parameters in the
  vision tower that lazy loads, against DINOv2-small's 22 million, and its
  download, which holds the text tower too, is 0.60 GB against 0.09 GB.
  DINOv2-small with registers matches DINOv3-small, the MulTaBench encoder, on
  ImageNet (87.3 against 87.0 ImageNet-ReaL linear accuracy); DINOv3 requires
  a sign-up to download. SigLIP 2 base is the strongest frozen network of its
  size there. CLIP ViT-B/16 is also the strongest general network in a study
  of galaxy redshifts from images (R² 0.43 on HSC and 0.47 on JWST, against
  0.38 and 0.44 for DINOv3-base). A network trained on galaxies does better
  still. Zoobot ConvNeXt-Nano is one: it learned to
  answer every Galaxy Zoo question at once, from 820,000 images of galaxies
  and over 100 million volunteer answers, and is the network that Zoobot's
  authors suggest starting with. It reads the central square of an image, of
  1/1.2 of its shorter side, at 224 by 224 pixels, with values in [0, 1] and
  no other normalization, as Zoobot's own evaluation reads a galaxy.
- **Time series.** On light curves of variable stars from ZTF, Chronos-T5
  embeddings beat Chronos-Bolt's on every classification metric, though
  features made for light curves beat every pretrained network. Chronos-T5
  reads one value per token. Chronos-2 has the best zero-shot forecasts of
  the public pretrained networks on GIFT-Eval and fev-bench, as its card
  reports, and reads the last 8,192 values in patches of 16.
  TimesFM, from Google, is a network of another family, a decoder trained on
  other data: TimesFM-2.5-200M on GIFT-Eval's pretraining set, Wikipedia page
  views, Google Trends and synthetic series, as its card lists. It reads the
  last 16,384 values in patches of 32. TimesFM-2.0-500M, its larger
  predecessor, reads the last 2,048, with the frequency indicator that its
  card recommends for data up to daily ("high frequency"). Both read a
  missing value filled in by linear interpolation, as their own forecasts
  fill it. Their embedding is the mean of their states over the patches that
  hold an observed value, since they have no summary token. TimesFM-3.0, the
  newest, ranks first among the foundation models on fev-bench, TIME and
  GIFT-Eval, as its repository reports, and its weights are non-commercial.
  It reads the last 15,360 values, and detrends a series that a line fits
  closely, as its forecast does.
  TiRex, from NXAI, is a recurrent network (an xLSTM) that led GIFT-Eval and
  Chronos-ZS at its release, ahead of TimesFM 2.0 and Chronos-Bolt, as its
  paper reports. It reads the last 2,048 values in patches of 32, and masks
  a missing value. Its embedding is the one its authors measured for
  classifying series: each layer's mean state over the observed patches,
  scaled to unit length, the 12 layers joined and standardized together
  (6,144 columns). On the univariate datasets of the UCR archive, it gave
  TiRex a mean accuracy of 0.80 with a random forest, the highest of the
  forecasting networks they compared (0.79 for TimesFM 2.0, 0.77 for
  Chronos-Bolt), against 0.75 for the last layer alone. No general network
  reads observation times or uncertainties, so the encoder reads an irregular
  light curve as evenly sampled. By default (`pooling="mean"`), it averages
  observed token states over time (`states + 2` columns, including `mean` and
  `scale`). With `pooling="spatial"`, it pools observed tokens into `n_bins` (16)
  sequence regions and `n_groups` (64) channel groups (`1026` total columns at
  defaults).
- **Spectra.** `lazy.spectrum.Pretrained` runs `moment-1-small` (the default) or
  `mantis-v2` directly in PyTorch from pinned `safetensors` weights. Neither
  model needs extra wrapper packages. Each spectrum has missing values filled
  linearly across gaps, held flat at the endpoints, and resampled to 512
  channels, with `mean` and `scale` appended. By default (`pooling="spatial"`),
  patch tokens are pooled into `n_bins` (16) spectral regions and `n_groups`
  (64) channel groups (`1026` total columns); `pooling="mean"` averages all
  tokens instead (`514` columns for `moment-1-small`, `258` for `mantis-v2`).

Issue [#344](https://github.com/biprateep/lazy-tfm/issues/344) gives the
sources and the figures of the published evaluations, and issue
[#608](https://github.com/biprateep/lazy-tfm/issues/608) the measurements on
MulTaBench.

### Images that are not 8-bit

The image networks read 8-bit RGB. An image of another type, such as a cutout
of fluxes, is stretched band by band first. With $a$ and $b$ the bounds of a
band's values $v$,

$$
x = \frac{v - a}{b - a}, \qquad
u = \min\!\left(1, \max\!\left(0,
    \frac{\operatorname{asinh}(s x)}{\operatorname{asinh}(s)}\right)\right),
$$

and the network reads $255\,u$. This is the stretch that studies of galaxy
images with general networks use, with the softening $s = 20$
(`stretch_softening`) and the bounds at the 1st and 99th percentiles
(`stretch_percentiles=(1, 99)`). `stretch` sets where the percentiles are
taken, and so what the stretch keeps:

| `stretch` | Bounds $a$, $b$ | The network reads | Columns appended by default |
| --------- | --------------- | ----------------- | --------------------------- |
| `"item"` (default) | the percentiles of the image's own band | each image's contrast, but not its brightness or its colour | the bounds `low0`, `low1`, `low2`, `high0`, `high1`, `high2` |
| `"context"` | the percentiles of all the band's pixels in the images that `fit` gets | brightness and colour, on one scale for every image, up to the clip at $b$ | `mean0` to `mean2`, `std0` to `std2`, `clipped0` to `clipped2` |

The appended columns keep what the stretch removes. A Tabularizer that
reduces them with the embedding may keep little of them: on mango_mass,
#669 found a separate source of statistics much better (see
[A block of statistics](#a-block-of-statistics)). They are statistics of
each band of the image before the stretch, one column per band; a grey
image's band is repeated as RGB's three. `append` chooses them, in order,
from:

- `"low"` and `"high"`: the bounds $a$ and $b$. With `"item"`, an image twice
  as bright has twice the bounds, and a redder one a higher ratio of the red
  band's bounds to the others.
- `"mean"` and `"std"`: the mean and the standard deviation of the band's
  pixels.
- `"clipped"`: the fraction of the band's flux above $a$ that lies above $b$,
  $\sum_p \max(v_p - b, 0) / \sum_p \max(v_p - a, 0)$, which the stretch
  saturates. With `"context"`, the cores of compact sources often lie above
  $b$; this column, the mean and the standard deviation carry the brightness
  that the clip removes.

An 8-bit image is not stretched: its bounds are 0 and 255, and nothing is
clipped. With `"context"`, `fit` reads every image and holds its pixels in
memory, and the images that are not 8-bit must all have one number of
bands. After
`fit`, `bounds_` holds the bounds and `clipped_` the fraction of each band's
flux in those images that the stretch saturates. Several single-band columns
of one object, each with an encoder of its own, keep the ratios between them
under either stretch: through the bounds with `"item"`, and through a fixed
scale per column with `"context"`. When fluxes span orders of magnitude, use `"item"` to keep faint contrast.
When shared brightness or colour across images carries signal, use `"context"`.

```python
encoder = lazy.image.Pretrained(stretch="context", stretch_percentiles=(1, 99.9))
encoder.fit(images).clipped_  # the fraction of each band's flux saturated
```

### Images that are not RGB

The networks read RGB, and `bands` sets how an image's bands reach them:

| `bands` | An image of 3 bands | An image of 1 band | Any other band count |
| ------- | ------------------- | ------------------ | -------------------- |
| `"auto"` (default) | read as RGB | embedded as grey | each band embedded alone, with a warning |
| `"each"` | each band embedded alone | embedded as grey | each band embedded alone |
| `"rgb"` | read as RGB | refused | refused |

A band embedded alone is a grey image, which the network reads as RGB of
that band repeated. The embeddings of an image's bands are joined in band
order, so a cutout of 4 bands gives 4 times the network's columns, named
`band0_0`, `band0_1`, ... `band3_<width - 1>`, and its appended statistics
one column per band. A grey image, of one band, is so read as RGB of its
band. Each band is stretched on its own, as above, and has its own
gradient: an attribution of a band's embedding reaches that band alone.

Under `"auto"`, `transform` warns once per call when some images have
neither one nor three bands, and names `bands`: setting it, to either value,
silences the warning. lazy never chooses which bands become red, green and blue. To read
a cutout of 5 bands as colour, build a 3-band image from the bands you
choose, in the order red, green, blue, and pass `bands="rgb"` to refuse any
other.

```python
encoder = lazy.image.Pretrained(bands="each")  # griz: 4 embeddings per image
```

Every image of a column gives one number of columns: images of one band and
of 3 read as RGB give the network's width, and may share a column; any other
number must be that of the first image that `fit` gets.

### How a network reads an image

lazy prepares the square of pixels that a network reads in torch, with the
settings of the processor saved with its weights, pinned in each network's
recipe ({class}`lazy.image.Pretrained`'s `recipes`). A recipe resizes an
image for its shorter side to have a set number of pixels and cuts the central
square, as DINOv2's and CLIP's processors do; resizes the whole image, as
SigLIP 2's does; or resizes the central square of a set share of the shorter
side, as Zoobot's preprocessing does. Its filter is bilinear or bicubic.

That is the default, `framing="crop"`, which cuts the edges of an image that
is not square. Two other framings keep the whole image, and give other
embeddings. `framing="pad"` resizes the longer side to the network's square,
224 pixels, keeps the aspect ratio, and pads the shorter side evenly on both
ends with the network's mean colour, which normalizes to 0 (mid-grey, 0.5, for
Zoobot, which has no normalization). `framing="native"` pads nothing: it
resizes the shorter side to 224 pixels (less if the longer side would then
pass 896 pixels, four squares) and each side to the nearest multiple of the
network's patch (14 pixels for DINOv2, 16 for SigLIP 2 and CLIP, 32
for Zoobot's total stride), and the network reads that size with its
position embeddings interpolated. A network trained on squares may read
other sizes less well, so compare the framings on your own data. With CLIP
ViT-B/16 and TabPFN v3.5, in the setup of [How the networks were
chosen](#how-the-networks-were-chosen), `"crop"` gave the lowest CRPS of the
three framings on two of these three tables of MulTaBench, and `"native"` on
the third; the change in CRPS against DINOv2-small with registers at
`"crop"` was:

| Table | `"crop"` | `"pad"` | `"native"` |
| ----- | -------: | ------: | ---------: |
| mango_mass | -15.2% | +0.4% | +14.6% |
| amazon_bestseller | -18.5% | -15.6% | -14.9% |
| painting_price | -3.7% | -2.0% | -4.4% |

```python
lazy.image.Pretrained(framing="pad")
```

Each axis is resampled with the weights of Pillow's resampling. The span
$[a, b)$ of an axis of $n$ pixels becomes $m$ pixels of width
$s = (b - a) / m$, centred at $c_i = a + (i + \tfrac12) s$, and

$$
y_i = \frac{\sum_{j=0}^{n-1} K\big((j + \tfrac12 - c_i) / \max(s, 1)\big)
    \, x_j}{\sum_{j=0}^{n-1} K\big((j + \tfrac12 - c_i) / \max(s, 1)\big)},
$$

where $K$ is the bilinear (triangle) or the bicubic kernel, so that the kernel
widens and smooths as it shrinks an image. The rows are resampled, then the
columns, each pass clipped to $[0, 255]$, as Pillow clips it. Unlike Pillow,
lazy does not round the values to 8 bits between the passes. Last, the values
are divided by 255 and normalized by the processor's mean and standard
deviation of each channel. Each step is differentiable, so a gradient method
of {doc}`interpretability` reaches each pixel of an 8-bit image. For an image
that is not 8-bit, it reaches the raw values, such as fluxes, through the
stretch.

By default (`layer="last"`), {class}`lazy.image.Pretrained` returns the final
embedding. Set `layer="mid"` for the middle block, or `layer="concat_mid_last"`
to join both.

### Rotated and flipped views

The networks are not invariant to a rotation or a flip of an image.
{class}`lazy.augment.Dihedral` shows a network one of the eight views of a
square, and an ensemble of pipelines with seeds of their own averages the
predictions over them; {doc}`augmentation` shows how.

### Citing

If you use a pretrained encoder, cite its network as well as LAZY:

- E5: Wang, L., et al. (2022). Text Embeddings by Weakly-Supervised
  Contrastive Pre-training. arXiv:2212.03533.
- BGE: Xiao, S., et al. (2024). C-Pack: Packed Resources for General Chinese
  Embeddings. SIGIR.
- all-MiniLM-L6-v2: Wang, W., et al. (2020). MiniLM. NeurIPS. Reimers, N.,
  and Gurevych, I. (2019). Sentence-BERT. EMNLP.
- GTE-ModernBERT: Li, Z., et al. (2023). Towards General Text Embeddings with
  Multi-stage Contrastive Learning. arXiv:2308.03281.
- Qwen3-Embedding: Zhang, Y., et al. (2025). Qwen3 Embedding: Advancing Text
  Embedding and Reranking Through Foundation Models. arXiv:2506.05176.
- DINOv2: Oquab, M., et al. (2024). DINOv2: Learning Robust Visual Features
  without Supervision. TMLR. Darcet, T., et al. (2024). Vision Transformers
  Need Registers. ICLR.
- SigLIP 2: Tschannen, M., et al. (2025). SigLIP 2. arXiv:2502.14786.
- CLIP: Radford, A., et al. (2021). Learning Transferable Visual Models From
  Natural Language Supervision. ICML.
- Zoobot: Walmsley, M., et al. (2023). Zoobot: Adaptable Deep Learning Models
  for Galaxy Morphology. JOSS, 8(85), 5312. Walmsley, M., et al. (2024).
  Scaling Laws for Galaxy Images. arXiv:2404.02973.
- Chronos: Ansari, A. F., et al. (2024). Chronos: Learning the Language of
  Time Series. TMLR.
- Chronos-2: Ansari, A. F., et al. (2025). Chronos-2: From Univariate to
  Universal Forecasting. arXiv:2510.15821.
- TimesFM: Das, A., Kong, W., Sen, R., and Zhou, Y. (2024). A Decoder-only
  Foundation Model for Time-series Forecasting. ICML.
- TiRex: Auer, A., et al. (2025). TiRex: Zero-Shot Forecasting Across Long
  and Short Horizons with Enhanced In-Context Learning. NeurIPS. Auer, A.,
  et al. (2025). Pre-trained Forecasting Models: Strong Zero-Shot Feature
  Extractors for Time Series Classification. arXiv:2510.26777. TiRex's
  licence asks a product that uses it to display "Built with technology
  from NXAI".
- MOMENT: Goswami, M., et al. (2024). MOMENT: A Family of Open Time-series
  Foundation Models. ICML.
- MantisV2: Feofanov, V., et al. (2026). MantisV2: Closing the Zero-Shot Gap in
  Time Series Classification with Synthetic Data and Test-Time Strategies.
  arXiv:2602.17868.

## The Tabularizer

{class}`lazy.Tabularizer` takes a map from a column to its encoder:

- a modality, `"image"`, `"spectrum"`, `"text"` or `"time"`, for the default
  encoder of that modality ({data}`lazy.encoders.DEFAULT_ENCODERS`);
- the name of an encoder, such as `"time_power_spectrum"`;
- an encoder, such as `lazy.text.Hashing(n_features=32)`.

An embedding can have many columns, such as the 192 of `image_pixels`, and a
table can have several columns of items. The Tabularizer gives its output one
budget of `n_columns` columns (default 120), whatever the number of columns of
items, so that the model's width does not grow with them.

The budget is shared by the *sources*: each embedding, each block of
statistics, and *the table*, the other columns as `remainder` gives them
([The default workflow](#the-default-workflow) lists them). Let source $k$
have the columns
$e_k \in \mathbb{R}^{w_k}$ of a row. Each column $j$ of each source is
standardized with its mean $\mu_{kj}$ and standard deviation $\sigma_{kj}$
over the context, $z_k = (e_k - \mu_k) / \sigma_k$. Source $k$ is computed
in a precision of machine epsilon $\epsilon_k$: float32's, $2^{-23}$, for the
pretrained encoders, whose networks compute in float32, and float64's,
$2^{-52}$, for the classical encoders and the table. A column whose
values in the context are all equal is constant, as is one with
$\sigma_{kj} \le 10\,\epsilon_k |\mu_{kj}|$, up to rounding; either
gets $\sigma_{kj} = 1$. Each source then gets
principal components of its own: component $i$ of source $k$ has the loadings
$c_{ki}$ and explains the variance $\lambda_{ki}$ of $z_k$ in the context.

All the components of all the sources are ranked together by their weighted
variance,

$$
s_{ki} = f_k^2\,\lambda_{ki}, \qquad f_k^2 = \frac{v_k}{m_k},
$$

where $m_k$ is the number of columns of $e_k$ that vary in the context, so
that source $k$ counts for a total variance of $v_k$. The $n$ components with
the largest $s_{ki}$ are kept (`n_columns`), after the first component of
every source, which is always kept if there is room. The output column of a
kept component is its score, $h_{ki} = c_{ki}^\top z_k$. `weights` sets
$v_k$:

| `weights` | $v_k$ | Effect |
|---|---|---|
| `"equal"` (default) | 1 | Every source counts the same, whatever its width. |
| `None` | $m_k$ | Every standardized column counts the same, so a wider source takes more of the budget. |
| a list | its entry $k$ | Each source counts as given: one entry per column of items, in the order of `columns`, then one for the table. |

Each reduced column of an embedding belongs to one column of items, and is
named after it, as `notes__pc0`. So a missing item is `NaN` in its own columns
alone: the model reads those as missing, and the row keeps what its other
items say. A missing item is left out of the fit of its embedding.

A source keeps only the components that its $n_k$ rows in the context span.
These are at most $n_k - 1$, and only those whose singular value
$\sqrt{(n_k - 1)\lambda_{ki}}$ exceeds

$$
\sqrt{(n_k - 1)\lambda_{k1}}\;w_k\;\epsilon_k,
$$

the threshold of {func}`numpy.linalg.matrix_rank` at that precision, with
the width $w_k$ in place of $\max(n_k, w_k)$: with $n_k$, a large context
would drop real directions, such as those of a float32 embedding below
about $10^{-4}$ of the leading variance at 100,000 rows. A
component below it holds only rounding, as would a column constant up to
rounding if it were scaled to unit variance. A model that ranks its inputs,
such as TabPFN v3.5, would read that rounding as signal. When the sources
have fewer components in all than `n_columns`, they keep them all, and fewer
columns, with a warning. With `noise_floor=True`, an embedding reduced by
PCA also leaves out its components below the noise of its width and rows
([The noise floor](#the-noise-floor)).

A table that a projection reduces, as with `table="reduce"`, gives columns
named `table__pc0` onwards, so a column of items named `table` is refused at
`fit` when the table is reduced. Each mixes the table's columns, so no output
column is one tabular column's alone. A
column of the table that is not numeric, such as a category, joins the table
through `categorical_encoder`: by default
{class}`~sklearn.preprocessing.OneHotEncoder`, fitted per column, which
groups the categories of less than 1% of the rows, and unseen ones, as one.
A category of `k` columns would weigh `k` times a numeric column once each
is standardized, so each of its columns is then scaled by $1/\sqrt{k-1}$,
and the category counts as one column. `categorical_encoder` takes any other
encoder, such as {class}`~sklearn.preprocessing.OrdinalEncoder`, of which a
copy is fitted per column; a transformer given as `remainder` encodes the
columns before they reach the table. A column of the
table is standardized with the mean and standard deviation of its finite
values in the context, a constant column or one with no finite value with a
standard deviation of 1. A missing or infinite value is read as its column's
mean, 0 once standardized, in the fit and at prediction. `remainder="drop"` leaves no
table.

The price of components that belong to one source is that a direction which
two sources share takes a column in each.

The standardization and the components are fitted on the rows given to
`fit`, the context, as the model is. Sources with no more than `n_columns`
columns between them pass unchanged: the embeddings with their encoders'
names, and the table's columns as `remainder` gives them, named
`remainder__<column>`, each keeping its type: a category reaches the model
as a category, for its own handling of them. `n_columns=None` keeps every
column of every source likewise.

`table="keep"` is a shortcut that takes the table out of the budget: it is
`table=lazy.Source(columns=None)`, described in
[Sources](#sources-budgets-methods-and-weights) below. The
embeddings alone are the sources, and share the `n_columns` columns as above;
a list of `weights` still ends with an entry for the table, which is then
ignored. The table's columns follow the reduced columns unchanged, as
`remainder` gives them and named `remainder__<column>`, each keeping its
type: a category reaches the model as a category, and a missing value as
`NaN`, as they would without a Tabularizer. The model's width is then at most
`n_columns` and the table's columns, so a wide table makes a wide context.
`table="reduce"` makes the table a source that `reducer` projects. On two of
MulTaBench's tables with images, texts and a table (fold 0, 5,000 training and
2,000 test rows, seeds 42 to 44, the default encoders, `n_columns=120`, an RTX
5080), `table="keep"` lowered the CRPS against `table="reduce"` on every seed:
by 4.5% to 8.8% with TabPFN v3.5 and 3.1%
to 5.8% with TabICL v2 on painting_price, whose table has 245 columns, and by
1.3% to 2.6% with either on letterboxd_movies, whose table has 23.

The budget only shrinks: sources with fewer columns than it are never
widened. The default, 120, is not yet measured on full data. The published
pipelines (MulTaBench, TabPFN's own text features, STRABLE) keep 30
components for one column of items; STRABLE measured 15 as worse than 30, and
60 or 120 as no better and slower, for one column. A pilot on a CPU, on ten of
MulTaBench's text tables at 512 training rows with TabPFN v3.5-fast, found
budgets of 30, 60 and 120 within 1% of each other in median CRPS, and 300
much worse on one table. These measurements predate the table's share of the
budget, when the tabular columns passed unreduced beside it.

The output is a DataFrame with the index of the input, and its columns carry
the names of `get_feature_names_out`, such as `notes__pc0` for a reduced
column or `remainder__price` for a column of the table that is selected raw,
so the model after it knows each column by name. The reduced columns are
float64. A search tunes the Tabularizer as any step, for example over
`tabularizer__n_columns`.

For another reduction, or a search over an encoder's own parameters, build a
{class}`~sklearn.compose.ColumnTransformer` of encoders and any other steps:
an encoder is a scikit-learn transformer on its own, and
{func}`~lazy.encoders.get_encoder` builds the default encoder of a modality,
as in `get_encoder("text")`.

### The default workflow

`lazy.Tabularizer(columns)` turns a table with columns of items into at most
`n_columns` columns (120 by default). This section says what it does by
default, and which setting changes each part; the sections around it give the
equations.

**Sources.** The budget of `n_columns` columns is shared among the
*sources*:

- the embedding of each column of items, by the column's encoder;
- the block of statistics of each column of images ({class}`lazy.image.Statistics`)
  and spectra ({class}`lazy.spectrum.Statistics`), beside its embedding (see
  [A block of statistics](#a-block-of-statistics));
- the table: the other columns, as `remainder` gives them.

A column of text or of time series has no block by default unless its `Source`,
`Tabularizer(statistics="all")`, or an explicit modality-matched `statistics`
setting asks for one. Columns already using `"image_statistics"` or
`"spectrum_statistics"` never receive a duplicate block. The block reads each
image as a file, a Pillow image or an array of shape (height, width) or (height,
width, channels); a column of other items, such as arrays with the channels
first, raises a `ValueError` at `fit` unless its block is off.

**Settings.** Each source has four settings, which a {class}`lazy.Source`
sets (see [Sources](#sources-budgets-methods-and-weights)). Their defaults:

| Setting | What it sets | Embedding | Block of statistics | Table |
|---|---|---|---|---|
| `method` | how the source is cut to its share | `reducer`, `"pca"` | `reducer`, `"pca"` | `"corr"` |
| `columns` | its budget: `"share"`, a share of `n_columns`; an integer, a budget of its own; `None`, the source unchanged outside `n_columns` | `"share"` | `"share"` | `"share"` |
| `weight` | its claim on the shared budget, its total variance | its column's entry of `weights` | its column's `Source`'s `weight` if set, else its column's entry of `weights` | its entry of `weights`, the last |
| `statistics` | a block of statistics beside the embedding | the Tabularizer's `statistics`: `True` for images and spectra, `"all"` for every registered modality, or `False` | none | none |

With `weights="equal"`, the default, every source's total variance is 1,
whatever its width.

**Methods.** A method comes from one of three families:

- **Project** makes new columns that mix the source's own: `"pca"`, the
  principal components; `"pls"`, the partial least squares directions, which
  read the targets; and `"random"`, random directions.
- **Select** keeps some of the source's own columns, raw. `"corr"` keeps
  those most associated with the ranks of the targets: by Spearman's test for
  a number, and by the Kruskal-Wallis test for a category of the table, whose
  statistic is $(n - 1)\,\eta^2$ with $\eta^2$ the correlation ratio of the
  ranks. Targets that are classes, given as strings, booleans or a pandas
  categorical, are read as classes: a number by the Kruskal-Wallis test of
  its ranks over the classes, a category by the chi-squared test of
  independence. Integers are numbers; pass classes of integers as a
  categorical, `pd.Series(y, dtype="category")`. `"qr"` and `"leverage"` keep the columns that span the source best,
  without the targets.
- **Pass** (`columns=None`) leaves the source unchanged, outside
  `n_columns`.

Selection suits the table, whose columns mean something alone; projection
suits an embedding, whose columns do not. `table` takes a `Source` or a
shortcut for one:

| Shortcut | Source | The table |
|---|---|---|
| `"corr"` (the default) | `Source(method="corr")` | selected by its association with the targets |
| `"reduce"` | `Source()` | projected by `reducer` |
| `"pca"`, `"pls"`, `"random"`, `"qr"`, `"leverage"` | `Source(method=...)` | cut by that method |
| `"keep"` | `Source(columns=None)` | passed unchanged, outside `n_columns` |

**Steps.** The Tabularizer fits the sources step by step:

1. **Encode** each column of items with its encoder. A column of images or
   spectra is also read by the statistics encoder of its block. Both read
   the items after the column's augmentations.
2. **Weight** each source: standardize each of its columns over the context,
   and scale the source to its total variance, 1 for every source with
   `weights="equal"`, whatever its width. A source's own `weight` replaces its
   entry of `weights`, so `weights=[1, 1, 1]` beside
   `"poster": lazy.Source("image", weight=3)` weighs the poster's embedding
   3. A weight of 0 ranks every component of the source, its first included,
   after every other source's. A weight only ranks components within the
   shared budget, so a `Source` with a budget of its own, or `columns=None`,
   refuses one.
3. **Allocate** the budget.
   - When the sources fit in `n_columns` together, each passes unchanged.
   - Otherwise the sources with a budget of their own take it first: an
     integer `columns` takes that many columns of `n_columns`, or the
     source's width if it is narrower, and `None` takes none, as it is
     outside the budget.
   - The other sources share what is left. Their weighted principal
     components are ranked together, and the top ones kept, at least the
     first of each source if there is room. A source's share $k$ is how many
     of its components are kept. A selection takes its share from its
     principal components' variance, so it counts as `"pca"` here.
   - When every source that shares is of one method, its components are
     ranked by that method's own score: the weighted variance for `"pca"`,
     the weighted gain out of fold for `"pls"`, and the weight by highest
     averages for `"random"`. When they are of
     several methods, as `reducer="pls"` beside `table="corr"`, every source
     is ranked by its principal components' variance, so that the scores
     share one unit, and each share is then cut by the source's own method.
     `"pls"` may keep fewer columns than its share; the rest go to no other
     source, and a warning says so.
   - By default every source counts as `"pca"`, so the shares follow the
     weighted variance of each source's principal components.
4. **Reduce** each source to $k$ columns by its method: by default, an
   embedding or a block to its first $k$ principal components, and the table
   to the $k$ columns of the smallest p-values by `"corr"`. A selected source
   whose $k$ covers its columns, the table's counted as `remainder` gives them
   before `categorical_encoder` widens a category, passes whole. The columns
   of its share that it does not use return to the sources still sharing,
   which are ranked again, until no selected source covers its columns. A
   projection whose $k$ covers its width keeps every component.
5. **Output** the reduced columns first, then the sources that pass whole,
   then the table's columns that pass or are selected. Selected columns keep
   the names they pass with, `remainder__<column>` for the table and the
   encoder's for an embedding, in the source's order. `origins_` says which
   source each output column comes from, `methods_` the method and $k$ of
   each source, and `selected_` the columns that each selection keeps, from
   the first chosen.

`"corr"` reads the targets, which a pipeline gives the Tabularizer. A `fit`
without them, outside a pipeline, reduces those sources by `"pca"` instead,
with a warning that names `table='corr'` and the ways out: pass `y`, or set
`table="reduce"`.

With `reducer="mlp"`, the trained reducer reads every source whole, the table
included, whether the default selects some of its columns or all of them, and
the defaults above set its floor: the default reduction it must beat, whose
width its output takes. Only a source passed by `columns=None`, as with
`table="keep"`, goes beside the network (see {doc}`adapter`). A torch module
as `reducer` has no floor, so it takes `table="reduce"` or `table="keep"`.

**Changing it.** Each part has a setting:

```python
columns = {"poster": "image", "synopsis": "text"}

# Every source projected by PCA, with no block of statistics.
lazy.Tabularizer(columns, table="reduce", statistics=False)

# The table's columns unchanged, outside the budget.
lazy.Tabularizer(columns, table="keep")

# No block for any column of images, or none for one column.
lazy.Tabularizer(columns, statistics=False)
lazy.Tabularizer(
    {"poster": lazy.Source("image", statistics=False), "synopsis": "text"}
)

# A block for a column of text too.
lazy.Tabularizer(
    {"poster": "image", "synopsis": lazy.Source("text", statistics=True)}
)

# The poster's block selected by "corr", with 10 columns of its own.
lazy.Tabularizer(
    {
        "poster": lazy.Source(
            "image", statistics=lazy.Source(method="corr", columns=10)
        ),
        "synopsis": "text",
    }
)

# The embeddings and the block by partial least squares; the table by "corr".
lazy.Tabularizer(columns, reducer="pls")

# The poster with 30 columns of its own, and the table weighing 2.
lazy.Tabularizer(
    {"poster": lazy.Source("image", columns=30), "synopsis": "text"},
    table=lazy.Source(method="corr", weight=2.0),
)

# Only the principal components above the noise floor.
lazy.Tabularizer(columns, noise_floor=True)
```

**Evidence.** [#685](https://github.com/biprateep/lazy-tfm/issues/685)
chose the defaults on 8 of MulTaBench's regression tables: fold 0, at most
5,000 training and 2,000 test rows, seeds 42 to 44, TabPFN v3.5 and TabICL v2,
CLIP ViT-B/16 and E5-small-v2, `n_columns=120` and equal weights. Against
`table="reduce", statistics=False`, the change in mean CRPS, averaged over the
16 pairs of a table and a model, was:

| Setting | Change |
|---|---|
| `table="corr"` | -1.3% |
| `statistics=True` | -4.5% |
| both, the block selected by `"corr"` | -5.3% |

On the 4 tables with images, over their 8 pairs, both settings with the block
selected by `"corr"` lowered it by 10.4%, and with the block reduced by PCA,
the default, by 11.1%. The block reduced by PCA did better than the block
selected by `"corr"` by 0.8% on average, and in 18 of 24 paired runs.

- **The block** had its largest effect on mango_mass, -31% to -39%; on the
  other tables with images it changed the CRPS by at most 0.4%.
- **`"corr"`** gained most on painting_price, -9.0% with TabPFN and -6.0%
  with TabICL. Its one loss beyond 1% was on wine_vivino_spain with TabICL,
  +1.6%, where `table="keep"` was +1.6% too: the loss comes from the table's
  raw columns rather than from the selection.
- **No setting was best everywhere.** On mango_mass with TabPFN, the block
  beside `table="reduce"` was 3 percentage points better than the
  default.

### The noise floor

On a small context, most of a wide embedding's principal components are
noise, yet each is ranked against the table's. At 200 rows of galaxies, a
512-column CLIP embedding took 94 to 96 of the 120 columns on three splits,
and `"corr"` kept 11 of the 13 columns of photometry
([#696](https://github.com/biprateep/lazy-tfm/issues/696)).
`noise_floor=True`, off by default, cuts each embedding's components at an
edge that the Marchenko-Pastur law sets for white noise of its width and
rows. It is a heuristic for sharing the budget of a small context, not a
test against noise (see *What the edge is* below).

For $m_k$ independent columns over $n_k$ rows, the eigenvalues of their
sample correlation matrix fill, as both grow, the Marchenko-Pastur interval,
whose upper edge is

$$
\lambda_{+,k} = \left(1 + \sqrt{\frac{m_k}{n_k - 1}}\right)^2,
$$

with the $n_k - 1$ degrees of freedom that the rows keep once centred. It is
6.8 for 512 columns at 200 rows, 2.9 at 1,000 and 1.5 at 10,000. Component
$i$ of source $k$ is kept only if

$$
\frac{\lambda_{ki}}{\bar\sigma_k^2} > \lambda_{+,k}, \qquad
\bar\sigma_k^2 = \frac{1}{m_k} \sum_j \operatorname{var}(z_{kj}),
$$

the variance it explains in units of the mean variance of the source's
columns that vary, which makes it an eigenvalue of their correlation matrix;
the first is always kept. A source of fewer than 2 rows, or with no column
that varies, keeps every component. The components below the edge leave the
ranking, so their columns go to the other sources that share the budget: a
selected table whose share then covers its columns passes whole. When the
sources have fewer components above the floor than the budget, they keep
them all, and fewer columns. That shortfall does not warn, as it is what the
floor is for: `noise_floor_` gives, for each embedding the floor cut, the
number of its components above its edge and the edge, and `methods_` the
columns it kept. A budget that its sources would leave short without the
floor, from too few rows or linearly dependent columns, still warns.

#### What the edge is

The edge would separate signal from noise if a source were a few strong
directions over white noise whose variance is the columns' mean. Neither
holds for real embeddings:

- **The edge's unit is the mean variance, not the noise's.** When a few
  directions carry much of the variance, the noise's own variance is
  smaller, so the edge is too high and cuts real directions. With 200 rows
  of 512 columns, one dominant direction and a weaker one whose eigenvalue,
  6.6 in units of the mean variance, is twice the noise's largest, 3.3, the
  edge of 6.8 cuts the weaker one.
- **An embedding's spectrum has no bulk of noise.** CLIP's eigenvalues on
  the MMU galaxies fall smoothly, as about $i^{-1.5}$, so the number of
  components above an edge depends on how the noise variance is estimated,
  not on a gap between signal and noise. At 200 rows the mean variance keeps
  12 components, the median of the spectrum against the Marchenko-Pastur
  median 57, and an estimate of the noise renewed after each component kept
  every one, 199.
- **The components it cuts are reproducible.** On two disjoint sets of 200
  galaxies, CLIP's 50th component lies 66% in the other set's first 100,
  against 19% by chance, though the floor keeps only the first 12.

So the floor gives a small context fewer of an embedding's weak directions,
and the other sources the columns freed. Whether that helps is a question
of the model and the table, not of noise.

#### When to use it

Try it when a small context shares the budget between a wide embedding and
narrower sources that carry the signal. On eight MulTaBench regression
tables, scored by TabPFN on one split, `noise_floor=True` changed the CRPS
on 256 training rows by:

- **Better** on four tables, over four fits each: mango_mass by 8.9%,
  wine_vivino_spain by 6.0%, letterboxd_movies by 5.1% and
  chocolate_bar_ratings by 1.8%. Each change is beyond twice its standard
  error.
- **Worse** on amazon_bestseller, by 5.1% over four fits, where it cut the
  embedding of the product photo from 103 columns to 18. Its weak
  directions carry information that the other sources do not.
- **Within 1%** on the other three, in a single fit each.

On the full training sets, five of the eight tables were unchanged: their
sources fit the budget, or the floor cut nothing they would keep.
mango_mass, with 364 rows, improved by 15%. The floor helped in two ways:

- **mango_mass and letterboxd_movies:** the columns it freed went to
  narrower sources, the image statistics and the table.
- **wine_vivino_spain and chocolate_bar_ratings:** the tables already passed
  whole, so the floor only made the output narrower, from 120 columns to 47
  and 66. The model's context had fewer weak directions of text embeddings.

Neither shows that the columns cut were noise. amazon_bestseller lost with
the same kind of cut, so the floor is off by default. When wide embeddings
(512 or more columns) overwhelm narrower sources on small contexts, try
`noise_floor=True`. When weak embedding directions carry signal, leave it
`False`.

The floor applies only to the embeddings of the columns of items that share
the budget and are reduced by `"pca"`, a `"pls"` that falls back to PCA
included, and so to the default reduction of `reducer="mlp"` and its
network's width. Every other source is ranked as without it:

- **The table**, under any `table`: selected, as by the default `"corr"`,
  reduced by `"pca"` or `table="reduce"`, or by PCA when `"corr"` gets no
  targets. Its columns are made by hand, narrow and often correlated, such
  as photometry, so it has few components above its edge though each column
  is informative: the floor would cut it by its own correlations. So the
  table never loses columns to the noise of an embedding, and keeps its own
  share. A one-hot category or a missing value read as its column's mean
  would also make its variances other than a correlation matrix's.
- **A block of statistics**, columns made by hand likewise.
- **A source with a budget of its own** (`columns=k`): no other source
  could take the columns that the floor would free.
- **`"pls"`** keeps only the directions whose cross-validated $Q^2$ is above
  0, its own test against noise.
- **`"random"`** draws its directions, so they have no spectrum to cut.

The floor acts only when the sources overflow the budget: sources that fit
in `n_columns` together, or `n_columns=None`, pass whole, as without it. So
the output can jump at the budget: an embedding of 60 columns of noise
passes whole with `n_columns=60`, and is cut to its first component with
`n_columns=59`.

### Sources: budgets, methods and weights

Each source, the embedding of a column of items, a block of statistics or
the table, can be given its own settings with {class}`lazy.Source`. A value of `columns` is a
`Source` or, for every default, the bare encoder; `table` is a `Source` or a
shortcut for one:

```python
lazy.Tabularizer(
    {
        "poster": lazy.Source("image", method="pca", columns=30),
        "synopsis": "text",  # every default
    },
    table=lazy.Source(method="corr"),  # or the shortcut table="corr"
    n_columns=120,
)
```

A `Source` has the four settings that [The default
workflow](#the-default-workflow) lists, with each source's default.

The methods of each family, in detail:

- **Project** makes new columns that mix the source's: `"pca"`, `"pls"` and
  `"random"`, as `reducer` makes them (see
  [Partial least squares and random directions](#partial-least-squares-and-random-directions)).
- **Select** keeps some of the source's own columns, raw, as `table="keep"`
  passes them. A category of the table counts as one column: it is selected
  whole, and reaches the model as a category.
  - `"corr"` keeps the columns whose association with the ranks of the
    targets given to `fit` has the smallest p-value, so that columns of any
    number of values compare on one scale. For a number of Spearman
    correlation $\rho$ over $n$ rows, it is the two-sided p-value of
    $t = \rho \sqrt{(n - 2) / (1 - \rho^2)}$ under Student's $t$ with
    $n - 2$ degrees of freedom, as `scipy.stats.spearmanr` gives it. For a
    category of $g$ values, it is the p-value of the Kruskal-Wallis test of
    the targets' ranks over its values, $H = (n - 1)\,\eta^2$ with
    $\eta^2$ the share of the ranks' variance between its values (corrected
    for ties), under $\chi^2$ with $g - 1$ degrees of freedom, as `scipy.stats.kruskal` gives it.
    For targets that are classes, $c$ of them, a number takes the p-value of
    the Kruskal-Wallis test of its own ranks over the classes, under
    $\chi^2$ with $c - 1$ degrees of freedom, and a category the p-value of
    Pearson's $\chi^2$ test of independence of its values and the classes,
    under $\chi^2$ with $(g - 1)(c - 1)$, as
    `scipy.stats.chi2_contingency(..., correction=False)` gives it. The log of each
    is ranked, so that a p-value below the smallest float64 still ranks: a
    continued fraction for the incomplete beta or gamma function gives it
    where scipy's log rounds to $-\infty$. Ties go in the columns' order,
    and a column that standardizing reads as constant comes last. A
    category of two values has $H = (n - 1)\rho^2$ of its 0/1 column, under
    $\chi^2$ with 1 degree of freedom rather than $t$; the two p-values
    meet as $n$ grows. At $n = 80$ the category's is 1.01 times the
    number's at $p = 0.05$, 1.33 times at $p = 10^{-3}$ and 4.6 times at
    $p = 10^{-6}$. A squared correlation ratio would not compare: for a
    category of 60 values that is noise it is about $59 / (n - 1)$, more
    than a number of $\rho = 0.15$ has.
  - `"qr"` keeps the columns that a column-pivoted QR of the standardized
    source picks first, each new one the farthest from the span of those
    before it. Residual norms within a relative $10^{-9}$ of each other
    tie, and the first column wins, so the first pick of a source whose
    standardized columns all have one norm is its first column.
  - `"leverage"` keeps those of the largest rank-$k$ leverage, the sum of a
    column's squared loadings on the source's first $k$ principal
    directions.
  - Beside a category, `"qr"` and `"leverage"` read each category as one
    unit: an orthonormal basis of its columns, of $g - 1$ dimensions at unit
    variance each, so that neither its number of values nor its scale sets
    its weight. `"qr"` then picks, at each step, the column or category
    whose residual has the largest squared norm per dimension, and
    `"leverage"` scores a category by its leverage per dimension. A table of
    numbers alone is read as it is. A category of many values that is
    noise has a leverage per dimension close to the mean, and is kept less
    often than a single column of noise.
- **Pass**, `columns=None`, leaves the source unchanged and outside
  `n_columns`. `table="keep"` is this.

`"pls"` with no targets raises an error.

With `reducer="mlp"`, each source's method and budget cut the default
reduction that the network must beat, and the network gives as many columns
as that default (see {doc}`adapter`). A block of statistics is one more
source of the network, as of the default. Neither a column of items nor a
block can pass unchanged beside it. A module reads every source together, so it takes no source's
method or budget but the table's `columns=None`.

When to select or project the table: the measurements of
[#608](https://github.com/biprateep/lazy-tfm/issues/608) compared, on
MulTaBench's 8 tables, a prototype of `"corr"`, `"qr"` and `"leverage"`
with `table="pca"` and `table="keep"`. Each of the 8 tables
has tabular columns beside its columns of items: images in 4
(amazon_bestseller, letterboxd_movies, mango_mass, painting_price), texts in
6, both in 2 (letterboxd_movies, painting_price). The setup was fold 0, seeds
42 to 44, at most 5,000 training and 2,000 test rows (364 to 5,000 training
rows), TabPFN v3.5 and TabICL v2, the embeddings of DINOv2-small with
registers and of E5-small-v2 reduced by PCA, `n_columns=120`, equal
weights, and an RTX 5080. The prototype's `"corr"` scored each column read as
numbers by its absolute Spearman correlation, a category by its columns'
largest, and left unused the share of a table that passed whole, so that it
gave 97 to 111 columns on three tables. The change in CRPS against
`table="pca"`, the mean over the seeds, was:

| Table | `"corr"`, TabPFN | `"corr"`, TabICL | `"keep"`, TabPFN | `"keep"`, TabICL |
|---|---|---|---|---|
| painting_price | -6.7% | -5.2% | | |
| amazon_bestseller | -3.3% | -0.6% | -3.5% | -0.9% |
| letterboxd_movies | -1.6% | -1.5% | | |
| chocolate_bar_ratings | +0.1% | -1.5% | -0.2% | -1.5% |
| book_price | -0.5% | -0.2% | -0.3% | -0.3% |
| mango_mass | -0.5% | -0.4% | -1.1% | 0.0% |
| rotten_tomatoes | +0.2% | 0.0% | +0.2% | -0.5% |
| wine_vivino_spain | +0.3% | +0.9% | +0.2% | +1.6% |

On the six tables where both were measured, `"corr"` came within 0.8
percentage points of `"keep"`, within the budget. `"qr"` and `"leverage"`,
measured on painting_price and letterboxd_movies alone, were much worse on
painting_price: +10.8% and +17.7% with TabPFN, +9.8% and +16.1% with TabICL;
on letterboxd_movies, -1.4% with TabPFN and -1.2% with TabICL, each. On
each seed's training rows, this release's `"corr"`, which ranks by
p-values, keeps the same columns of the table as the prototype on
painting_price and letterboxd_movies, at the table's share of the budget
there (68 to 71 columns, and 21), in the same order on painting_price; the
other six tables were not checked again.

So `"corr"` suits a wide table that predicts the target through some of
its columns, when the targets are known at `fit`; `"keep"` passes every
column when the budget can hold them; and a projection keeps the table's
variance when no few columns carry it.

### A block of statistics

A column of items can have a block of statistics beside its embedding, a source
of its own. `statistics` sets it on the column's `Source` or on the Tabularizer,
whose default is `True`:

```python
lazy.Tabularizer(
    {
        "poster": "image",    # Tabularizer's statistics=True: image_statistics
        "spec": "spectrum",   # Tabularizer's statistics=True: spectrum_statistics
        "cover": lazy.Source("image", statistics=False),  # opt out
        "curve": lazy.Source("time", statistics=True),    # opt in
    },
    n_columns=120,
)
```

`statistics` accepts:

- `False`: no block on a column unless its own `Source` asks for one.
- `True` (default): {class}`lazy.image.Statistics` for each `"image"` column and
  {class}`lazy.spectrum.Statistics` for each `"spectrum"` column.
- `"all"` (`Tabularizer` only): the default statistics encoder for every
  registered modality (`image`, `spectrum`, `text`, `time`).
- An encoder or encoder name: scopes the `Tabularizer` block to columns of that
  encoder's modality alone, dropping defaults on other modalities and opting in
  matching `"text"` or `"time"` columns.
- A `Source` of the block: sets the block's `method`, `columns`, `weight`, and
  optional `encoder` (`None` keeps `"image"` and `"spectrum"` defaults; a
  non-`None` encoder scopes the block to that encoder's modality alone).

The block reads the column's items after the column's augmentations, once
for both encoders, and it is reduced as every source is: standardized,
weighted, given a share of `n_columns` and cut to it. Its method is its
`Source`'s, or else `reducer`, as an embedding's is, whatever the table's
method: by default, its principal components. Its weight is its `Source`'s, or else, if the block shares the
budget, the column's `Source`'s `weight`, or else the column's entry of
`weights`: a column's weight, given either way, weighs both its embedding
and its block. Its columns are
named `<column>__statistics__<name>`, as `poster__statistics__mean0`, or
`poster__statistics__pc0` onwards when projected, and reach the output
where step 5 of [The default workflow](#the-default-workflow) puts a
source's; `embedding_names_` lists them after
the embedding's. `methods_` and `origins_` key the block `("statistics",
column)` beside the embedding's `("items", column)`; `statistics_` holds
its fitted encoder; `sources_` gives `("items", column)` for both, so that
removing the column at the Tabularizer's output removes both blocks.
Groups of the names, or of `origins_`, separate them (see
{doc}`interpretability`).

The default block of a column of images reads as many channels as the
column's encoder, if it has `n_channels`, or else as the first image that
is not missing has: 1 for an array of two dimensions or a grey image file,
the length of the last axis for an array of three, and 3 for any other
image file, which reads as RGB.

Beside a block, {class}`lazy.image.Pretrained` with `append=None` (its
default) keeps none of its appended statistics in the embedding. What the
stretch removes and {class}`lazy.image.Statistics` does not hold joins the
block, first: the bounds under `stretch="item"`, named `stretch_low0` to
`stretch_low2` and `stretch_high0` to `stretch_high2` for RGB, and the
fraction clipped under `"context"`, `stretch_clipped0` to
`stretch_clipped2`, one column per band of an image whose bands are
embedded alone. The
mean and the standard deviation are the block's own. The embedding then
holds the network's columns alone. An `append` given is kept in the
embedding, and the encoder used alone appends as above.

[#669](https://github.com/biprateep/lazy-tfm/issues/669) measured the idea
before the block existed, with two columns of items: on one fold of
mango_mass, 182 test rows, giving the image a second source of statistics
(`image.Pretrained` beside an `image_statistics` column of the same images)
lowered CRPS by 29% to 44% (29.0%, 34.3%, 38.5% and 43.5% in the four
rows of its table) against `append=("mean", "std")` reduced with the
embedding. [The default workflow](#the-default-workflow) gives the
measurements of the block itself.

### Partial least squares and random directions

`reducer="pls"` and `reducer="random"` keep other directions of each
standardized source $z_k$ in place of its principal components. The rest
holds as above: the output column of a kept direction $c_{ki}$ is its score
$h_{ki} = c_{ki}^\top z_k$, `components_` holds the directions, a missing item
is `NaN` in its own columns alone, the forward pass of the gradient methods
gives the columns that `transform` gives, and sources with no more than
`n_columns` columns between them pass unchanged. Neither trains a network.
Their columns are named `notes__pls0` and `notes__rp0` onwards.

PCA keeps the directions of largest variance in a source, which need not be
those that predict the target: a frozen encoder's leading components can
describe what a picture or a text is about rather than the quantity to
predict. Partial least squares (`"pls"`) keeps the directions whose scores
covary most with the targets $y$ given to `fit`, as PLS1 by NIPALS. On the
source's $n_k$ rows of $z_k$, centred, $Z^{(1)}$, and their targets, centred,
$\tilde y$,

$$
w_{ki} = \frac{Z^{(i)\top} \tilde y}{\lVert Z^{(i)\top} \tilde y \rVert},
\quad t_{ki} = Z^{(i)} w_{ki},
\quad p_{ki} = \frac{Z^{(i)\top} t_{ki}}{t_{ki}^\top t_{ki}},
\quad Z^{(i+1)} = Z^{(i)} - t_{ki} p_{ki}^\top,
$$

each weight $w_{ki}$ with its largest element positive. The output columns
are the scores $t_{ki}$, the products of the rows with the rotations, the
columns of $C_k = W_k (P_k^\top W_k)^{-1}$: scikit-learn's
`PLSRegression(scale=False).x_rotations_` on $z_k$. The targets are first
divided by their largest absolute value, and again once centred, which
changes neither the directions nor what follows, and keeps every product
within float64's range.

A share of the targets' variance that a score explains in the context would
reward fitting the context: $w_k$ columns of noise explain a share of about
$w_k / (n_k + w_k)$ of any target on $n_k$ rows. So the components are
judged out of fold instead. The source's rows are shuffled into $K = 5$
folds, from `SeedSequence([random_state, k])` with $k$ the source's place in
`columns` (`random_state=None` as 0). Each fold is predicted by PLS1 fitted
on the other folds, with $a$ components; those rows are standardized on their
own means and standard deviations, and the held-out rows with them, as the
fit on all the rows is standardized on all of them. Then

$$
Q^2_{ka} = 1 - \frac{\mathrm{PRESS}_{ka}}{\mathrm{PRESS}_{k0}},
\qquad
\sigma_{ka} = \frac{n_k}{\mathrm{PRESS}_{k0}}
\frac{\operatorname{sd}_f\!\left(\mathrm{PRESS}_{kaf} / n_f\right)}{\sqrt{K}},
$$

where $\mathrm{PRESS}_{kaf}$ sums the squared errors of fold $f$'s $n_f$
predictions, $\mathrm{PRESS}_{ka}$ those of all the folds, and
$\mathrm{PRESS}_{k0}$ those of the other folds' mean target; $\sigma_{ka}$
is the standard error of $Q^2_{ka}$, from the spread of the folds' mean
squared errors. A source keeps its components $1$ to $a^*_k$, fitted on all
its rows, by the one-standard-error rule: with $\hat a_k$ the $a$ of the
largest $Q^2_{ka}$, $a^*_k$ is the fewest components with
$Q^2_{ka} \ge Q^2_{k\hat a} - \sigma_{k\hat a}$, and the source keeps none
unless $Q^2_{ka^*} > \sigma_{ka^*}$. Two
components whose $Q^2$ differ by less than the folds can tell apart count as
one, so the choice rarely follows the shuffle or a single row, and a source
whose components predict by less than one standard error keeps nothing. Each
component's gain $g_{ki}$ is the slope of the least concave majorant of the
points $(0, 0)$ and $(a, Q^2_{ka})$ for $a \le a^*_k$, over the component's
step: the gains are positive, do not increase, add up to $Q^2_{ka^*}$, and a
component that predicts nothing alone but sets up the next one that does
shares its slope. All the components are ranked together by

$$
s_{ki} = v_k \, g_{ki},
$$

with the total variance $v_k$ that `weights` gives, and the first component
of every source is kept, if there is room, as for PCA. A source with fewer
than $4K = 20$ rows, too few to tell the folds' errors apart, is not
cross-validated and keeps no column. A source that keeps no column is named
in a warning, with the reason. If no source that `"pls"` reduces keeps
one, those sources are reduced by `"pca"` instead, and the warning says so,
whatever passes, is kept or is selected beside them: their share of the
budget is never left empty. So `"pls"` often keeps fewer than `n_columns`
columns.

The PLS1 of a source, on all its rows and in each fold, stops when the
columns left are rounding, $\lVert Z^{(i)} \rVert_F \le \lVert Z^{(1)}
\rVert_F \, w_k \, \epsilon_k$, the threshold of the principal components
with the Frobenius norm in place of the largest singular value; or at a
weight whose covariance is within the rounding of the values,

$$
\lVert Z^{(i)\top} \tilde y \rVert \le
\lVert Z^{(1)} \rVert_F \, \lVert \tilde y \rVert \, \epsilon_k,
$$

the most that a relative error of $\epsilon_k$ in each value can move it; and
at $\min(w_k, n_k - 1, n)$ components. The cross-validation costs $K$ more
fits of PLS1, each up to that stop. An embedding is fitted on its rows that
have an item and their targets, the table on every row. `fit` without `y`,
or with a target that is not finite, raises an error when PLS reduces. The
context's columns still come from directions fitted to the context's
targets, as for an encoder trained on the context.

With few columns, PLS1 can need more than one component for a direction that
predicts: its first weight is the columns' covariance with the targets, which
a direction of large variance pulls on whenever it covaries with them at all
in the sample.

A random projection (`"random"`) keeps orthonormal directions of each source
drawn uniformly at random: the Q of the QR decomposition of
$\min(w_k, n)$ rows of standard normal draws, from
`SeedSequence([random_state, k])` with $k$ the source's place in `columns`
(the table's after them; `random_state=None` draws as 0). Direction $i$
depends on the first $i$ rows drawn alone, so a smaller budget keeps the first
directions of a larger one, and a source's directions do not depend on the
other sources. Each direction has unit length, so its column has a variance
of $m_k / w_k$ on average over the draws. With no variance to rank them by,
the sources share the budget in proportion to their $v_k$, by Sainte-Laguë's
highest averages, which rank direction $i$ of source $k$ by

$$
s_{ki} = \frac{v_k}{2i - 1}
$$

after the first of every source. A source narrower than its share keeps all
its columns, and the rest go to the others; a source with no column that
varies has $v_k = 0$.

## Classical encoders

The classical encoders are baselines that need no download, and work offline.

### Time series

A time series is a row of a numeric array, or a sequence of numbers of any
length. Values that are not finite are dropped, and the rest is read as evenly
sampled. A series with no finite value, such as a band with no observation in a
window, is a missing item, as `None` is. We write $x_1, \dots, x_n$ for the
values that remain, $m$ for their mean and $s$ for their standard deviation.

{class}`lazy.time.Statistics` gives 13 columns:

| Column | Value |
| ------ | ----- |
| `mean`, `std` | $m$ and $s$ |
| `min`, `q25`, `median`, `q75`, `max` | the quartiles |
| `skewness` | the mean of $((x_t - m)/s)^3$ |
| `kurtosis` | the mean of $((x_t - m)/s)^4$, minus 3 |
| `slope` | the least-squares slope of $x_t$ on $t$, per sample |
| `autocorrelation` | $\sum_t (x_t - m)(x_{t+1} - m) \,/\, \sum_t (x_t - m)^2$ |
| `roughness` | the mean of $\lvert x_{t+1} - x_t \rvert$ |
| `length` | $n$ |

A statistic that a series does not define, such as the skewness of a constant
series, is 0.

{class}`lazy.time.PowerSpectrum` (formerly `lazy.time.Spectrum`, retained as
a deprecated alias emitting `FutureWarning`) describes the periodic content.
The discrete
Fourier transform $\hat x_k$ of the series, less its mean, splits its variance
among the frequencies $f_k = k/n$ cycles per sample, for $0 < f_k \le 1/2$:

$$
s^2 = \sum_{0 < f_k \le 1/2} P_k, \qquad
P_k = \frac{w_k \lvert \hat x_k \rvert^2}{n^2},
$$

with $w_k = 2$, except $w_k = 1$ at $f_k = 1/2$. Octave $j$ holds the
frequencies

$$
2^{-j-2} < f_k \le 2^{-j-1},
$$

and the last octave holds every frequency below. The columns are each octave's
share of the variance, from `octave0` (the fastest variations) downwards;
`peak`, the frequency of the largest $P_k$; and `mean` and `scale`, $m$ and
$s$, which the shares leave out. The octaves do not depend on $n$, so series
of different lengths compare. A constant series gives zeros but for its
`mean`.

### Spectra

A spectrum is a 1D numeric array of intensities along a fixed wavelength,
frequency or bin axis. Non-finite entries (`NaN` or `inf`) mark masked channels
without trimming or shifting grid indices. An item with no finite entry is
missing (`NaN` row).

{class}`lazy.spectrum.Statistics` extracts 60 domain-agnostic summary features by
default (`n_bins=16`, `n_peaks=3`, `n_troughs=2`). It computes 13 global
coverage, distribution, polynomial continuum trend and roughness features. It
also adds `mean` and `std` relative to the global median and scale within
`n_bins` equal-index regions, plus continuum-subtracted `position`, amplitude
and `prominence` of the top local peaks and troughs. For frozen foundation
embeddings of spectra, see [Pretrained encoders](#pretrained-encoders)
({class}`lazy.spectrum.Pretrained`).

### Images

An image is an array of shape (height, width) or (height, width, channels),
the path of an image file, or a Pillow image. An array keeps its values and
may have any number of channels. A file is read as 8-bit values with 1 (grey),
3 (RGB) or 4 (RGBA) channels, except a file of one channel of more than 8
bits, such as a 16-bit or floating-point TIFF, which keeps its values and is
read with one channel. Every image of a column has `n_channels` channels, and
every pixel is finite, except in an image with no finite pixel, which is a
missing item. By default, `n_channels=None`, each image is read with its own
channels, as {class}`lazy.image.Pretrained` reads it: an 8-bit file or
Pillow image as RGB, grey included, a file of one channel of more than 8
bits as one channel, and an array as it is, 1 channel for two dimensions and
the length of the last axis for three. `fit` takes the number of the first
image that is not missing, and an image of another number is refused. Set
`n_channels` to read every file in one mode, such as `n_channels=1` for grey.

{class}`lazy.image.Statistics` gives 8 columns per channel: the mean, the
standard deviation, the minimum, the three quartiles and the maximum of the
channel's values, and `gradient`, the mean absolute difference between
neighbouring pixels. It ignores where things are in the image.

{class}`lazy.image.Pixels` keeps where things are. It cuts the image into
`size` by `size` equal cells, and gives the mean of each channel over each
cell. A pixel that straddles two cells counts in each by the area inside it,
so images of different sizes give the same columns, and the mean of the image
is kept.

### Text

A text is one `str`.

{class}`lazy.text.Statistics` gives 8 columns: the numbers of `characters` and
of `words`, the mean `word_length`, the share of the words that are
`distinct`, and the shares of the characters that are `digits`, `uppercase`,
`punctuation` (ASCII's) and `whitespace`. A word is a run of characters
between whitespace.

{class}`lazy.text.Hashing` is scikit-learn's
{class}`~sklearn.feature_extraction.text.HashingVectorizer`. Each n-gram of a
lower-cased text adds or subtracts 1 in the column that its hash names, and
each row is scaled to unit length. A last column, `norm`, keeps the length
the row had, which grows with the text's number of n-grams. By default the n-grams are of 2 to 4
characters inside each word, which suits short texts and tolerates spelling
variants; `analyzer="word"` hashes words. Hashing keeps no vocabulary, so the
encoder stays frozen. A method that learns its vocabulary from the data, such
as TF-IDF, is not an encoder; use scikit-learn's transformer as a pipeline
step for that.

## Your own network

{class}`lazy.encoders.Network` makes an encoder of any `torch.nn.Module`, such
as a network trained elsewhere on images like yours, without a subclass. It
runs the module frozen, in evaluation mode, and gives its output on each item
as the embedding.

```python
encoder = lazy.encoders.Network(cnn)  # cnn: (n, bands, height, width) -> (n, d)
lazy.Tabularizer({"cutout": encoder})
```

- **Items.** `modality` says what the module reads: `"image"` (the default),
  `"spectrum"`, `"time"` or `"text"`. An image is read as its array, with any number of
  bands, such as five bands of fluxes, with no stretch and no resizing.
  `preprocess` maps a batch to the module's input, and `output` picks the
  embedding from its output; the class's reference gives their defaults.
- **Gaps.** A value of a series that is not finite is a gap. With
  `missing="interpolate"`, the default, the module reads the series with
  each gap filled linearly between the nearest finite values before and after
  it in its channel, and with an end held at the nearest finite value, as
  {func}`numpy.interp` fills it. Training and the gradient read the same
  filled series: a filled value is a fixed linear function of its finite
  neighbours, so its attribution goes to them. A series of which a channel
  has no finite value, such as a light curve with no observation in one
  passband, has nothing to fill that channel from: it is a missing item,
  with a row of `NaN`, which `fit` and training pass over, and `transform`
  warns once of how many it found. `missing="refuse"` raises an error at
  any gap instead. An image must have finite pixels, whatever `missing`
  says, since a fill along one axis would depend on the image's
  orientation.
- **Gradients.** If `preprocess`, the module and `output` are written in
  torch, a gradient reaches the pixels or the values of a series, and
  {func}`lazy.interp.explain` attributes them. Otherwise the encoder is a
  barrier.
- **Cache.** The key holds the module's class, a digest of its weights, and
  the names of `preprocess` and `output`, which must then be functions of a
  module. An edit of a function that keeps its name keeps the key, so `cache`
  is off by default.

### Training it on the context

By default `Network` does not train the module. With `train`, `fit` first
trains its copy of the module on the items and targets it gets, then freezes
it. In a pipeline, the {class}`~lazy.Tabularizer` passes the context's targets
to each encoder's `fit`; augmentations do not get them. {class}`lazy.encoders.Supervised` is the trainer that
lazy provides: a temporary linear head predicts the bin of each target, among
`n_bins` bins of equal count, and is dropped after training. AdamW trains the
module and the head together, and early stopping on a held-out share of the
context keeps the best weights. When `fit` receives class targets (strings,
booleans, pandas categoricals, or targets from a pipeline ending in a
classifier), `Supervised` classifies those classes directly instead of binning,
with a stratified validation split.

```python
encoder = lazy.encoders.Network(
    cnn, train=lazy.encoders.Supervised(epochs=50), random_state=0
)
```

- **In-sample features.** The context's embeddings come from a network trained
  on those same rows, so they fit the context better than a query's embeddings
  do. The held-out share limits this, but does not remove it. On photometric
  redshifts from galaxy images, features of a network trained on the context
  itself kept almost all of the gain of a network trained on other galaxies
  ([#578](https://github.com/biprateep/lazy-tfm/issues/578)).
- **Your own trainer.** `train` is any function `train(network, items, y,
  random_state)` that changes the weights in place. `network` is a torch module
  that maps a batch (a tensor of items of one shape, or a list of texts) to
  their embeddings on the autograd graph; its parameters are those of the copy.
  The class's reference gives the details.
- **Seeds.** `random_state` seeds the trainer. A Tabularizer with a seed sets it
  when it is `None`. Dropout, batch normalization and some GPU operations are
  not seeded by it, so two fits can still differ.
- **Frozen parts.** A parameter whose `requires_grad` is `False` in the module
  you pass stays as it is, so you can freeze a pretrained backbone and train
  only the last layers.
- **Without targets.** `fit` without `y` calls `train` with `y=None`, for a
  trainer that needs no target. `Supervised` needs them.
- **Cache.** The digest of the trained weights keys the embeddings. A network
  trained again, on other rows or with another seed, has other weights, so the
  cache saves work only within one fit.

## The cache

Every encoder takes `cache`. With `cache=True`, the row of each item is filed
on disk and never computed twice ({doc}`../adding_an_encoder` describes the
files). The pretrained encoders default to `cache=True`, so a cross-validation
or a second session runs each network once per item. The classical encoders
default to `cache=False`: computing a row costs less than reading its file.
`image.Pretrained` caches every statistic of each band with the network's
embedding, and `append` chooses among them after the cache, so a change of
`append` runs no network again.
