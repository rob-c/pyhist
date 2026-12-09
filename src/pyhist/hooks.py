"""Host extension hooks for random streams, attached function lists, and fitting."""

from __future__ import annotations

from typing import Any

from . import errors as _errors

__all__ = [
    "fit_object",
    "get_random",
    "is_function",
    "listed",
    "make_function",
    "use_fit_hook",
    "use_function_hooks",
    "use_listed_hook",
    "use_random_getter",
]

_RANDOM_GETTER: Any = None
_DEFAULT_RNG: Any = None
_FIT_HOOK: Any = None
_LISTED_HOOK: Any = None
_FUNCTION_CLS_GETTER: Any = None


def use_random_getter(getter: Any) -> None:
    """Register a callable returning the active default random generator."""
    global _RANDOM_GETTER
    _RANDOM_GETTER = getter


def get_random() -> Any:
    """Return the active default random generator (lazy ``pyrandom.TRandom3`` standalone)."""
    global _DEFAULT_RNG
    if _RANDOM_GETTER is not None:
        return _RANDOM_GETTER()
    if _DEFAULT_RNG is None:
        from pyrandom import TRandom3

        _DEFAULT_RNG = TRandom3()
    return _DEFAULT_RNG


def use_fit_hook(hook: Any) -> None:
    """Register the host fitting callable backing :meth:`Histogram.fit`."""
    global _FIT_HOOK
    _FIT_HOOK = hook


def fit_object(*args: Any, **kwargs: Any) -> Any:
    """Delegate :meth:`Histogram.fit` to the registered host fitter."""
    if _FIT_HOOK is None:
        raise _errors.unsupported_error(
            "no fitter is registered with pyhist; install xrdroot or register one via "
            "pyhist.hooks.use_fit_hook()"
        )
    return _FIT_HOOK(*args, **kwargs)


def use_listed_hook(hook: Any) -> None:
    """Register the callback resolving a histogram's attached function list."""
    global _LISTED_HOOK
    _LISTED_HOOK = hook


def listed(core: dict[str, Any]) -> list[Any]:
    """Return the attached function list on ``core``."""
    if _LISTED_HOOK is not None:
        out: list[Any] = _LISTED_HOOK(core)
        return out
    return core.setdefault("fFunctions", [])  # type: ignore[no-any-return]


def use_function_hooks(cls_getter: Any) -> None:
    """Register a callable returning the host ``Function`` class for ``FillRandom``."""
    global _FUNCTION_CLS_GETTER
    _FUNCTION_CLS_GETTER = cls_getter


def _function_cls() -> Any:
    if _FUNCTION_CLS_GETTER is None:
        return None
    return _FUNCTION_CLS_GETTER()


def is_function(obj: Any) -> bool:
    """Whether ``obj`` is an instance of the registered ``Function`` class."""
    cls = _function_cls()
    if cls is not None and isinstance(obj, cls):
        return True
    return callable(getattr(obj, "integral", None)) and hasattr(obj, "dimensions")


def make_function(name: str, formula: str, **kwargs: Any) -> Any:
    """Construct a named function via the registered ``Function`` class."""
    cls = _function_cls()
    if cls is None:
        raise _errors.unsupported_error(
            f"FillRandom({name!r}) needs a registered Function implementation; install xrdroot "
            "or register one via pyhist.hooks.use_function_hooks()"
        )
    return cls(name, formula, **kwargs)
