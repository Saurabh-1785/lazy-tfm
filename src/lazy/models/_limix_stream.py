# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Running LimiX-2's network: once over the context, then query by query.

LimiX-2's transformer alternates, in every layer, attention across a row's
feature tokens, an MLP, and attention across rows ("sample attention"). Only
the last couples rows, and in it every row -- context or query -- attends to
the *context* rows alone (upstream: ``x_kv = x[:, :eval_pos]``). So the
context's input to each layer's sample attention is all a query needs from
the context, and it does not depend on the queries. :func:`prefill` runs the
context through the network once and keeps those inputs; :func:`decode` runs
only the query rows, attending to the cache. The answers equal upstream's
forward pass on the stacked rows up to float rounding: on CPU the logits
agree to about 2e-5, as closely as two chunkings of the same queries do.

Two further differences from upstream's ``LimiXPredictor`` remove a
dependence on how the queries are chunked:

* the feature positional embedding -- a random draw -- comes from a dedicated
  ``torch.Generator`` seeded per member, not from the global generator,
  which the encoder of a LimiX source before commit a917fa0 advances by an
  amount set by the chunk's size before drawing it (a draw of noise for
  masked cells, discarded at inference);
* the features arrive already preprocessed on the context alone
  (:mod:`lazy.models._limix_preprocess`).

A third removes a dependence on the device: the generator is a CPU one, and
the embedding is drawn in float32 on the CPU and moved to the network's
device (:func:`_add_embeddings`), since a CUDA generator gives another stream
than a CPU one for the same seed.

:func:`forward` is the uncached path (``kv_cache=False``): upstream's own
forward pass on context and queries stacked. This is a private module.

Typical usage example:

  network = load_network(checkpoint, device="cuda")
  member = Member(x_context, y_standardised, seed=0)
  cache = prefill(network, member)
  logits = decode(network, member, cache, x_query)
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import dataclasses
import functools
import io
import math
import pathlib
import threading
from typing import Any

import numpy as np
import numpy.typing as npt

from lazy import _typing
from lazy.models import _limix_source

__all__ = [
    "Member",
    "cache_bytes",
    "cache_supported",
    "decode",
    "forward",
    "forward_graph",
    "forward_graph_cached",
    "load_network",
    "prefill",
]


@dataclasses.dataclass
class Member:
    """One ensemble member's context, as the network sees it.

    Attributes:
        x: Preprocessed context features, shape (n_rows, n_features).
        y: Standardized regression targets or permuted class codes, shape
            (n_rows,).
        seed: Seed of the feature positional embedding's generator.
        task: ``"regression"`` or ``"classification"``.
    """

    x: _typing.FloatArray
    y: _typing.FloatArray
    seed: int
    task: str = "regression"


# Mutable global state by design: ``sys.stdout`` is one per process, so the
# swaps that silence upstream's prints take turns.
_SILENCE = threading.Lock()


@contextlib.contextmanager
def _silenced() -> Iterator[None]:
    """Discards what is printed to stdout inside it, one thread at a time.

    ``contextlib.redirect_stdout`` swaps the process's ``sys.stdout``; two
    threads that overlap would restore it in the wrong order and leave it on
    a discarded buffer.

    Yields:
        None.
    """
    with _SILENCE, contextlib.redirect_stdout(io.StringIO()):
        yield


def load_network(checkpoint: pathlib.Path, device: str) -> Any:
    """Builds LimiX-2's network from its checkpoint, ready for inference.

    The checkpoint is read with ``weights_only=True``: it holds tensors and a
    config dict, so nothing in it is executed.

    Args:
        checkpoint: The ``LimiX-2.ckpt`` file.
        device: The torch device to put it on.

    Returns:
        The upstream ``FeaturesTransformer``, in eval mode, drawing its
        feature positional embedding with :func:`_add_embeddings`.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    loading = _limix_source.load().loading
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with _silenced():  # upstream prints
        network, _ = loading.load_from_checkpoint(state)
    network.add_embeddings = functools.partial(
        _add_embeddings, network.feature_positional_embedding
    )
    return network.to(device).eval()


def cache_supported(network: Any) -> bool:
    """Whether :func:`decode` implements this network's layer layout.

    It mirrors upstream's ``EncoderBaseLayer.forward`` for pre-norm layers
    with output norms and one, non-isolated sample attention -- LimiX-2's
    layout. Another checkpoint may differ; then the uncached path serves.
    """
    stack = network.transformer_encoder
    layers = list(stack.layers)
    return all(
        layer.pre_norm
        and layer.all_norm
        and not layer.seq_attn_isolated
        and sum(_is_sample_attention(step) for step in layer.layer_steps) == 1
        for layer in layers
    ) and not 0 <= stack.cls_only_start_layer < len(layers)


def cache_bytes(network: Any, n_rows: int, n_features: int, dtype: Any) -> int:
    """The memory :func:`prefill`'s cache takes for one member.

    Args:
        network: The loaded network.
        n_rows: Context rows.
        n_features: Preprocessed feature columns.
        dtype: The torch dtype the cache is held in.

    Returns:
        The size in bytes.
    """
    groups = math.ceil(n_features / network.features_per_group)
    tokens = groups + network.y_token_k
    layers = len(network.transformer_encoder.layers)
    itemsize = dtype.itemsize
    return int(n_rows * tokens * network.embed_dim * layers * itemsize)


def prefill(
    network: Any, member: Member, *, mixed_precision: bool
) -> list[Any]:
    """Runs the context through the network and keeps what queries need.

    Args:
        network: The loaded network.
        member: The member's context.
        mixed_precision: Run under autocast (CUDA only).

    Returns:
        Each layer's context input to its sample attention, shape
        (1, n_rows, n_tokens, embed_dim).
    """
    device = _device_of(network)
    with _inference(device, mixed_precision=mixed_precision):
        return _context_cache(network, *_encode(network, member, None))


def decode(
    network: Any,
    member: Member,
    cache: list[Any],
    x_query: _typing.FloatArray,
    *,
    mixed_precision: bool,
) -> _typing.FloatArray:
    """The query rows' bucket or class logits, attending to a prefilled context.

    Args:
        network: The loaded network.
        member: The member's context, as prefilled.
        cache: What :func:`prefill` returned for it.
        x_query: Preprocessed query features, shape (n_queries, n_features).
        mixed_precision: Run under autocast (CUDA only).

    Returns:
        Logits over buckets or classes, shape (n_queries, width).
    """
    device = _device_of(network)
    with _inference(device, mixed_precision=mixed_precision):
        tokens = _encode(network, member, x_query)
        return _numpy(
            _decoded(
                network,
                *_query_rows(len(member.y), *tokens),
                cache,
                task=member.task,
            )
        )


def forward(
    network: Any,
    member: Member,
    x_query: _typing.FloatArray,
    *,
    mixed_precision: bool,
) -> _typing.FloatArray:
    """The query rows' bucket or class logits from upstream's forward pass.

    Args:
        network: The loaded network.
        member: The member's context.
        x_query: Preprocessed query features, shape (n_queries, n_features).
        mixed_precision: Run under autocast (CUDA only).

    Returns:
        Logits over buckets or classes, shape (n_queries, width).
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    device = _device_of(network)
    x = np.concatenate([member.x, x_query]).astype(np.float32)
    with _inference(device, mixed_precision=mixed_precision):
        return _numpy(
            _task_output(
                network,
                torch.from_numpy(x).to(device),
                _tensor(member.y, device),
                member.seed,
                task=member.task,
            )
        )


def forward_graph(
    network: Any,
    x_context: Any,
    y: npt.NDArray[np.floating[Any]],
    x_query: Any,
    *,
    seed: int,
    mixed_precision: bool,
    task: str = "regression",
) -> Any:
    """:func:`forward`, on torch's autograd graph.

    The network's activations are recomputed in the backward pass rather
    than kept, so that a caller looping over members holds one member's
    at a time. The recomputation draws the same feature positional
    embedding, from a generator seeded afresh.

    Args:
        network: The loaded network.
        x_context: Preprocessed context features, a torch tensor of shape
            (n_rows, n_features).
        y: The context's standardized targets or class codes, shape
            (n_rows,).
        x_query: Preprocessed query features, a torch tensor of shape
            (n_queries, n_features).
        seed: The member's seed.
        mixed_precision: Run under autocast (CUDA only).
        task: ``"regression"`` or ``"classification"``.

    Returns:
        Logits over the network's buckets or classes, a torch tensor of
        shape (n_queries, width) that keeps the features' gradients.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.
    from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

    device = _device_of(network)
    x = torch.cat([x_context, x_query]).to(device, torch.float32)
    targets = _tensor(y, device)

    def logits(rows: Any) -> Any:
        """The queries' logits, from the context and queries stacked."""
        return _task_output(network, rows, targets, seed, task=task)[0]

    with _autocast(device, mixed_precision=mixed_precision):
        return checkpoint.checkpoint(logits, x, use_reentrant=False)


def forward_graph_cached(
    network: Any,
    x_context: Any,
    y: npt.NDArray[np.floating[Any]],
    x_query: Any,
    *,
    seed: int,
    mixed_precision: bool,
    cache: list[Any] | None = None,
    task: str = "regression",
) -> Any:
    """:func:`forward_graph`, the context prefilled once without autograd.

    As :func:`prefill` and :func:`decode`, but the queries stay on torch's
    graph, and no gradient reaches the context. The whole pass is recomputed
    in the backward pass rather than kept, so that a caller looping over
    members holds nothing of one member's between its forward and backward
    passes; the encoder, which reads context and queries together, runs
    over both. Within that recomputation the encoder and each layer are
    recomputed again rather than kept, so that the backward pass holds the
    context's cache and one layer's activations: a layer's attention keeps
    its keys and values of the whole context, about twice the layer's
    cache. A cache that :func:`prefill` made of the same context is read
    instead, which leaves the cache out of the pass's memory. The network
    must pass :func:`cache_supported`.

    Args:
        network: The loaded network.
        x_context: Preprocessed context features, a torch tensor of shape
            (n_rows, n_features).
        y: The context's standardized targets or class codes, shape
            (n_rows,).
        x_query: Preprocessed query features, a torch tensor of shape
            (n_queries, n_features).
        seed: The member's seed.
        mixed_precision: Run under autocast (CUDA only).
        cache: What :func:`prefill` returned for this context, targets and
            seed, or None to build it.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        Logits over the network's buckets or classes, a torch tensor of
        shape (n_queries, width) that keeps the queries' gradients.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.
    from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

    device = _device_of(network)
    x = torch.cat([x_context.detach(), x_query.to(x_context.device)]).to(
        device, torch.float32
    )
    targets = _tensor(y, device)
    encoded = functools.partial(
        _query_tokens, network, targets, seed, task=task
    )
    forward_pass = [True]

    def logits(rows: Any) -> Any:
        """The queries' logits against a cache of the context."""
        built = _LazyCache(
            functools.partial(
                _prefilled, network, targets, seed, rows, task=task
            )
        )
        # Tensors pass positionally, which the outer checkpoint discards.
        hidden, feature_mask, y_type = checkpoint.checkpoint(
            encoded, rows, use_reentrant=False
        )
        output = _decoded(
            network,
            hidden,
            feature_mask,
            y_type,
            built if cache is None else cache,
            checkpointed=True,
            task=task,
        )[0]
        if forward_pass[0]:
            # The recomputation keeps its cache for the layers' own.
            built.drop()
        return output

    with _autocast(device, mixed_precision=mixed_precision):
        output = checkpoint.checkpoint(logits, x, use_reentrant=False)
    forward_pass[0] = False
    return output


def _query_tokens(
    network: Any,
    targets: Any,
    seed: int,
    rows: Any,
    *,
    task: str = "regression",
) -> tuple[Any, Any, Any]:
    """The query rows of :func:`_encode_rows`, the context's rows first."""
    return _query_rows(
        len(targets),
        *_encode_rows(network, rows, targets, seed, task=task),
    )


def _prefilled(
    network: Any,
    targets: Any,
    seed: int,
    rows: Any,
    *,
    task: str = "regression",
) -> list[Any]:
    """:func:`_context_cache` of the context's rows, without autograd."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    with torch.no_grad():
        return _context_cache(
            network,
            *_encode_rows(
                network, rows[: len(targets)], targets, seed, task=task
            ),
        )


class _LazyCache:
    """A context's cache, built when a layer first reads it."""

    def __init__(self, build: Callable[[], list[Any]]) -> None:
        """Takes the function that builds the cache."""
        self._build = build
        self._layers: list[Any] | None = None

    def __getitem__(self, index: int) -> Any:
        """The context input to one layer's attention."""
        if self._layers is None:
            self._layers = self._build()
        return self._layers[index]

    def drop(self) -> None:
        """Lets the cache go; a later read builds it again."""
        self._layers = None


def _task_output(
    network: Any, x: Any, y: Any, seed: int, *, task: str = "regression"
) -> Any:
    """Upstream's regression or classification output for stacked rows.

    Args:
        network: The loaded network.
        x: Context rows then query rows, float32, shape (n_rows + n_queries,
            n_features).
        y: Context targets or class codes, float32, shape (n_rows,).
        seed: The member's seed, for its feature positional embedding.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        Logits, shape (1, n_queries, width).
    """
    task_name = "Classification" if task == "classification" else "Regression"
    output = network(
        x=x[None],
        y=y[None],
        eval_pos=len(y),
        task_type=task_name,
        feature_positional_embedding_generator=_generator(seed),
    )
    if task == "classification":
        return _decode_cls_output(network, output)
    return output["reg_output"][0]


def _reg_output(network: Any, x: Any, y: Any, seed: int) -> Any:
    """Upstream's regression output for a context and its queries."""
    return _task_output(network, x, y, seed, task="regression")


def _decode_cls_output(network: Any, output: Any) -> Any:
    """Extracts class logits and reverses ``cls_random_mapping`` if enabled."""
    logits = output["cls_output"]
    if network.config_dict.get("cls_random_mapping", False):
        mapping = output["cls_process_config"]["cls_head_mapping"]
        logits = logits.gather(
            dim=-1, index=mapping.expand(*logits.shape[:-1], -1)
        )
    return logits


def _encode(
    network: Any, member: Member, x_query: _typing.FloatArray | None
) -> tuple[Any, Any, Any]:
    """Upstream's encoder over the context, and the queries if any.

    Returns:
        The tokens (1, n_rows, n_tokens, embed_dim), the feature mask (or
        None) and the task types (1, n_rows), as a tuple.
    """
    device = _device_of(network)
    x = member.x if x_query is None else np.concatenate([member.x, x_query])
    return _encode_rows(
        network,
        _tensor(x, device),
        _tensor(member.y, device),
        member.seed,
        task=member.task,
    )


def _encode_rows(
    network: Any,
    x: Any,
    y: Any,
    seed: int,
    *,
    task: str = "regression",
) -> tuple[Any, Any, Any]:
    """Upstream's encoder over context rows, then any query rows.

    Args:
        network: The loaded network.
        x: The rows, float32 on the network's device, shape (n_rows,
            n_features); the first ``len(y)`` are the context.
        y: The context's standardized targets or class codes, float32, shape
            (n_context,).
        seed: The member's seed, for its feature positional embedding.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        The tokens (1, n_rows, n_tokens, embed_dim), the feature mask (or
        None) and the task types (1, n_rows), as a tuple.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    task_name = "Classification" if task == "classification" else "Regression"
    features = {"data": x[None], "mask": torch.isnan(x[None]).to(torch.int32)}
    # With no queries upstream prints a warning that this is self-attention;
    # it is, by design.
    with _silenced():
        tokens, feature_mask, y_type, *_ = network._encoder(  # noqa: SLF001 - upstream exposes no encoder API.
            features,
            {"data": y[None]},
            len(y),
            None,
            None,
            None,
            task_name,
            _generator(seed),
        )
    return tokens, feature_mask, y_type


def _context_cache(
    network: Any, tokens: Any, feature_mask: Any, y_type: Any
) -> list[Any]:
    """Each layer's context input to its sample attention.

    Args:
        network: The loaded network.
        tokens: The context's tokens, from :func:`_encode_rows`.
        feature_mask: Its feature mask, or None.
        y_type: Its task types.

    Returns:
        One tensor per layer, shape (1, n_rows, n_tokens, embed_dim).
    """
    cache = []
    hidden = tokens
    for layer in network.transformer_encoder.layers:
        captured: list[Any] = []
        hidden = _run_layer(
            layer, hidden, feature_mask, y_type, capture=captured
        )
        cache.append(captured[0].to(tokens.dtype))
    return cache


def _query_rows(
    n_context: int, tokens: Any, feature_mask: Any, y_type: Any
) -> tuple[Any, Any, Any]:
    """The query rows of :func:`_encode_rows`' outputs.

    Args:
        n_context: The context's rows, which come first.
        tokens: The tokens, shape (1, n_rows, n_tokens, embed_dim).
        feature_mask: The feature mask, or None.
        y_type: The task types, shape (1, n_rows).

    Returns:
        The same three, of the query rows alone.
    """
    return (
        tokens[:, n_context:],
        None if feature_mask is None else feature_mask[:, n_context:],
        y_type[:, n_context:],
    )


def _decoded(
    network: Any,
    hidden: Any,
    feature_mask: Any,
    y_type: Any,
    cache: Sequence[Any] | _LazyCache,
    *,
    checkpointed: bool = False,
    task: str = "regression",
) -> Any:
    """The query rows' logits, attending to a context's cache.

    Args:
        network: The loaded network.
        hidden: The queries' tokens, from :func:`_query_rows`.
        feature_mask: Their feature mask, or None.
        y_type: Their task types.
        cache: The context's, from :func:`_context_cache`, or a
            :class:`_LazyCache`.
        checkpointed: Recompute each layer in the backward pass, reading
            its cache when it runs, rather than keep it.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        Logits over buckets or classes, shape (1, n_queries, width).
    """
    from torch.utils import checkpoint  # noqa: PLC0415 - an optional extra.

    stack = network.transformer_encoder
    emb_layer = (
        getattr(stack, "cls_y_emb_layer", stack.reg_y_emb_layer)
        if task == "classification"
        else stack.reg_y_emb_layer
    )
    target_tokens = None
    for index, layer in enumerate(stack.layers):

        def run(hidden: Any, layer: Any = layer, index: int = index) -> Any:
            """One layer, attending to its cache."""
            return _run_layer(
                layer, hidden, feature_mask, y_type, context=cache[index]
            )

        hidden = (
            checkpoint.checkpoint(run, hidden, use_reentrant=False)
            if checkpointed
            else run(hidden)
        )
        if index == emb_layer:
            target_tokens = hidden[:, :, -network.y_token_k :].clone()
    if target_tokens is None:  # the embedding is the last layer's
        target_tokens = hidden[:, :, -network.y_token_k :]
    if task == "classification":
        target_tokens = network.cls_y_encoder_out_norm(target_tokens)
        target_tokens = network.flatten_y_tokens(target_tokens)
        output = network.decoder_for_clasification_task(
            target_tokens, 0, y_type, None
        )
        return _decode_cls_output(network, output)
    target_tokens = network.reg_y_encoder_out_norm(target_tokens)
    target_tokens = network.flatten_y_tokens(target_tokens)
    output = network.decoder_for_regression_task(target_tokens, 0, y_type, None)
    return output["reg_output"][0]


def _run_layer(
    layer: Any,
    hidden: Any,
    feature_mask: Any,
    y_type: Any,
    *,
    context: Any = None,
    capture: list[Any] | None = None,
) -> Any:
    """Upstream's ``EncoderBaseLayer.forward``, attending to ``context``.

    The layer is pre-norm with output norms, and its sample attention takes
    its keys and values from ``context``. With ``context`` None the rows
    attend to themselves -- the prefill, where they are the context -- and
    ``capture`` collects the attention's input.
    """
    for index, (step, norm) in enumerate(
        zip(layer.layer_steps, layer.layer_norms, strict=True)
    ):
        residual = hidden
        hidden = norm(hidden)
        if _is_sample_attention(step):
            if capture is not None:
                capture.append(hidden)
            keys = hidden if context is None else context
            attention = layer.sequence_attentions[step.keywords.get("index", 0)]
            hidden = attention(
                x=hidden.transpose(1, 2),
                x_kv=keys.transpose(1, 2),
                y_type=y_type,
            )[0].transpose(1, 2)
        elif isinstance(step, functools.partial):
            hidden = step(hidden, feature_mask, 0, y_type=y_type)
        else:
            hidden = step(hidden, y_type=y_type)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        hidden = layer.output_layer_norms[index](hidden)
        hidden = hidden.add_(residual.to(dtype=hidden.dtype))
    return hidden


def _is_sample_attention(step: Any) -> bool:
    """Whether a layer step is its attention across rows."""
    return (
        isinstance(step, functools.partial)
        and getattr(step.func, "__name__", "") == "call_sequence_attention"
    )


def _inference(device: Any, *, mixed_precision: bool) -> Any:
    """Upstream's inference context: no autograd, autocast on CUDA."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    stack = contextlib.ExitStack()
    stack.enter_context(torch.inference_mode())
    stack.enter_context(_autocast(device, mixed_precision=mixed_precision))
    return stack


def _autocast(device: Any, *, mixed_precision: bool) -> Any:
    """Upstream's autocast: on CUDA only, when mixed precision is asked.

    It is float16, whatever the type of an autocast around it.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=mixed_precision and device.type == "cuda",
    )


def _generator(seed: int) -> Any:
    """A fresh CPU generator for the feature positional embedding."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    return torch.Generator().manual_seed(int(seed))


def _add_embeddings(project: Any, x: Any, *, generator: Any = None) -> Any:
    """Upstream's ``FeaturesTransformer.add_embeddings``, drawn on the CPU.

    Upstream draws on ``x``'s device in ``x``'s dtype. This draws float32
    on ``generator``, a CPU generator, then casts to ``x``'s device and
    dtype: the same draw on every device, and upstream's own on a CPU in
    float32. It holds no state, so members of any seed and any thread share
    it. It takes the network's projection rather than the network, so that
    the network does not refer to itself and is freed as soon as it is
    dropped.

    Args:
        project: The network's ``feature_positional_embedding`` layer.
        x: Feature tokens, shape (batch, n_rows, n_groups, embed_dim); the
            embedding is added to it in place.
        generator: The member's CPU generator, from :func:`_generator`, or
            None for torch's global one, as upstream allows.

    Returns:
        ``x``.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    embeddings = torch.randn(
        (x.shape[2], x.shape[3] // 4), dtype=torch.float32, generator=generator
    )
    embeddings = project(embeddings.to(x))
    x += embeddings[None, None]
    return x


def _tensor(values: npt.NDArray[np.floating[Any]], device: Any) -> Any:
    """A float32 tensor on ``device``."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    return torch.from_numpy(np.asarray(values, dtype=np.float32)).to(device)


def _device_of(network: Any) -> Any:
    """The device the network's weights live on."""
    return next(network.parameters()).device


def _numpy(logits: Any) -> _typing.FloatArray:
    """Logits (1, n, n_buckets) as a float32 array (n, n_buckets)."""
    return logits.float().squeeze(0).cpu().numpy()
