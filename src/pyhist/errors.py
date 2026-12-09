"""Exception hierarchy and host-override seam for ``pyhist``."""

from __future__ import annotations

__all__ = [
    "HistError",
    "FormatError",
    "UnsupportedFeatureError",
    "use_error_types",
    "format_error",
    "unsupported_error",
]


class HistError(Exception):
    """Base exception for ``pyhist`` histogram operations."""


class FormatError(HistError):
    """Raised when a histogram, axis, or efficiency record is malformed."""


class UnsupportedFeatureError(HistError):
    """Raised when an unsupported histogram operation or dimension is requested."""


_FORMAT_ERROR: type[Exception] = FormatError
_UNSUPPORTED_ERROR: type[Exception] = UnsupportedFeatureError


def use_error_types(
    format_error_type: type[Exception] | None = None,
    unsupported_error_type: type[Exception] | None = None,
) -> None:
    """Install host exception classes raised by ``pyhist``."""
    global _FORMAT_ERROR, _UNSUPPORTED_ERROR
    if format_error_type is not None:
        _FORMAT_ERROR = format_error_type
    if unsupported_error_type is not None:
        _UNSUPPORTED_ERROR = unsupported_error_type


def format_error(message: str) -> Exception:
    """Construct the active format-error exception with ``message``."""
    return _FORMAT_ERROR(message)


def unsupported_error(message: str) -> Exception:
    """Construct the active unsupported-feature exception with ``message``."""
    return _UNSUPPORTED_ERROR(message)
