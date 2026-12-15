# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Warnings that point at the user's line, not at lazy's own code."""

import contextlib
import inspect
import os
from typing import Any
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
# The name that contextlib's frames carry, which a relocated interpreter's
# compiled files may keep from their build rather than take from __file__.
_CONTEXTLIB_FILE = contextlib.ContextDecorator.__call__.__code__.co_filename
# The modules of scikit-learn whose code lazy's classes run as their own
# methods: the mixins' fit_transform, the wrapper of transform that
# set_output adds, and the Pipeline that LazyPipeline extends, which fits
# its steps through joblib's Memory. Told by name, which a relocated
# environment keeps.
_INHERITED = frozenset(
    {
        "joblib.memory",
        "sklearn.base",
        "sklearn.pipeline",
        "sklearn.utils._set_output",
    }
)


class LazyWarning(UserWarning):
    """The base of lazy's own warning classes.

    Deprecations stay ``FutureWarning``, and notices about the runtime state,
    such as an incomplete cached snapshot, stay ``RuntimeWarning``.
    """


def warn(message: str, category: type[Warning]) -> None:
    """Issues a warning attributed to the first caller outside lazy.

    The frames of ``contextlib`` are passed over too: a context manager or
    decorator that lazy wraps around its own methods, such as
    ``own_precision``, puts one between lazy's frames. So are those of the
    code that lazy's classes inherit from scikit-learn: the mixins'
    ``fit_transform``, the wrapper that ``set_output`` puts around a
    ``transform``, and ``Pipeline``'s methods, with the ``joblib.Memory``
    they fit the steps through.

    Args:
        message: The warning's text.
        category: Its class.
    """
    # On Python 3.12, skip_file_prefixes does not skip the "<string>" frame
    # of the __init__ that dataclasses generates (the warning then points at
    # "<string>"), so count the frames to pass. A "<string>" frame of any
    # other function, such as exec, is the caller's own code.
    frame = inspect.currentframe()
    level = 1
    while (
        frame is not None
        and frame.f_back is not None
        and (
            frame.f_code.co_filename.startswith(_PACKAGE_DIR)
            or frame.f_code.co_filename == _CONTEXTLIB_FILE
            or frame.f_globals.get("__name__") in _INHERITED
            or (
                frame.f_code.co_filename == "<string>"
                and frame.f_code.co_name == "__init__"
            )
        )
    ):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)


class _Default(str):
    """A default that equals its string and is not any string a caller passes.

    ``is`` tells it from the same string passed on purpose.
    """


POINT_DEFAULT = _Default("mode")
"""The default of the point-estimate argument, until it becomes the median."""
# Any: the Normalization Literal does not accept a str subclass.
NORMALIZATION_DEFAULT: Any = _Default("trapezoid")
"""The default of ``Grid.normalization``, until it becomes the histogram."""


def resolve_default(value: str, argument: str, new: str) -> str:
    """Warns if a caller left out ``argument``, and returns the old default.

    Args:
        value: The argument as received.
        argument: Its name, for the message.
        new: The default of lazy 0.8.0.

    Returns:
        ``value`` as a plain string.
    """
    if isinstance(value, _Default):
        warn(
            f"{argument} was not passed: its default changes from "
            f"{str(value)!r} to {new!r} in lazy 0.8.0. Pass "
            f"{argument}={str(value)!r} to keep today's behaviour, or "
            f"{argument}={new!r} to adopt the new one now.",
            FutureWarning,
        )
        return str(value)
    return value
