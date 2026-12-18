"""``Domain``: the nodes of a statistic map and which of them are neighbours."""

from __future__ import annotations

from . import _arrays
from . import _neurostats as _core

_CONN = (6, 18, 26)


def check_conn(conn) -> None:
    if conn not in _CONN:
        raise ValueError(f"conn must be one of {_CONN}, got {conn}")


class Domain:
    """Adjacency over the in-mask voxels of a 3-D volume, or any CSR graph.

    Node order for mask-built domains is C-order over the mask (numpy
    ``ravel`` order), so ``stat[mask]`` is already in node order.
    """

    __slots__ = ("_core", "shape", "mask")

    def __init__(self, core, shape, mask):
        self._core = core
        self.shape = shape
        self.mask = mask

    @classmethod
    def from_mask(cls, mask, conn: int = 6) -> "Domain":
        flat, shape, mask = _arrays.mask_volume(mask)
        check_conn(conn)
        return cls(_core.Domain.from_mask(flat, shape, conn), shape, mask)

    @classmethod
    def from_volume(cls, shape, conn: int = 6) -> "Domain":
        shape = tuple(int(s) for s in shape)
        if len(shape) != 3:
            raise ValueError(f"shape must have 3 entries, got {shape}")
        check_conn(conn)
        return cls(_core.Domain.from_volume(shape, conn), shape, _arrays.full_mask(shape))

    @classmethod
    def from_csr(cls, indptr, indices) -> "Domain":
        """Caller-built CSR adjacency: symmetric, no self-loops or repeated neighbours, or ``ValueError``."""
        return cls(_core.Domain.from_csr(*_arrays.csr(indptr, indices)), None, None)

    @classmethod
    def from_adjacency(cls, adj, n: int | None = None) -> "Domain":
        """Any object with ``.tocoo()`` (scipy sparse). Symmetrised, self-loops
        dropped, duplicate edges merged, explicitly stored zeros are not edges;
        ``shape`` and ``mask`` are ``None``."""
        return cls(_core.Domain.from_csr(*_arrays.csr_from_adjacency(adj, n)), None, None)

    @property
    def n_nodes(self) -> int:
        return self._core.n_nodes

    @property
    def n_edges(self) -> int:
        return self._core.n_edges

    def __repr__(self) -> str:
        return f"Domain(n_nodes={self.n_nodes}, n_edges={self.n_edges}, shape={self.shape})"
