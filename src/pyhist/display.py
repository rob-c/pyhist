"""Display and notebook-representation mixin with pluggable plotting hooks."""

from __future__ import annotations

from html import escape as _escape
from typing import Any

from . import errors as _errors

__all__ = ["Displayed", "use_display_hooks"]

_PLOT_HOOK: Any = None
_HTML_HOOK: Any = None


def use_display_hooks(plot_hook: Any = None, html_hook: Any = None) -> None:
    """Register host plotting and notebook HTML rendering callbacks."""
    global _PLOT_HOOK, _HTML_HOOK
    if plot_hook is not None:
        _PLOT_HOOK = plot_hook
    if html_hook is not None:
        _HTML_HOOK = html_hook


class Displayed:
    """Drawing and notebook display mixin shared by histograms, profiles, and efficiencies."""

    __slots__ = ()

    def plot(
        self, ax: Any = None, backend: str | None = None, option: str = "", **style: Any
    ) -> Any:
        """Draw this object through the registered plotting backend."""
        if _PLOT_HOOK is None:
            raise _errors.unsupported_error(
                "no plotting backend is registered with pyhist; install xrdroot or register a "
                "plot hook with pyhist.display.use_display_hooks()"
            )
        return _PLOT_HOOK(self, ax, backend, option, **style)

    def _repr_html_(self) -> str:
        if _HTML_HOOK is None:
            return f"<pre>{_escape(repr(self))}</pre>"
        return str(_HTML_HOOK(self))

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, str]:
        return {"text/plain": repr(self), "text/html": self._repr_html_()}
