"""Primitive storage descriptions for histogram arrays without ROOT file I/O."""

from __future__ import annotations

from typing import NamedTuple


class Prim(NamedTuple):
    typename: str
    code: str
    size: int


ARRAYS: dict[str, Prim] = {
    "TArrayC": Prim("int8", "b", 1),
    "TArrayS": Prim("int16", "h", 2),
    "TArrayI": Prim("int32", "i", 4),
    "TArrayL": Prim("int64", "q", 8),
    "TArrayL64": Prim("int64", "q", 8),
    "TArrayF": Prim("float32", "f", 4),
    "TArrayD": Prim("float64", "d", 8),
}
