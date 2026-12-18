from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

class Domain:
    @staticmethod
    def from_volume(shape: tuple[int, int, int], conn: int) -> Domain: ...
    @staticmethod
    def from_mask(mask: NDArray[np.bool_], shape: tuple[int, int, int], conn: int) -> Domain: ...
    @staticmethod
    def from_csr(indptr: NDArray[np.uint32], indices: NDArray[np.uint32]) -> Domain: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def n_edges(self) -> int: ...

def tfce(
    domain: Domain,
    stat: NDArray[np.float64],
    e: float,
    h: float,
    start: float | None,
    step: float | None,
    weighting: str,
    tail: str,
) -> NDArray[np.float64]: ...

F64 = NDArray[np.float64]
U32 = NDArray[np.uint32]
# (max_t, max_tfce, exceed, stat_obs, tfce_obs, n, q, failed, sum_t)
Stored = tuple[F64, F64 | None, U32 | None, F64, F64 | None, int, int, int, F64 | None]
# (stat_obs, tfce_obs, max_t, max_tfce, exceed, n, q, df, failed, sum_t)
Out = tuple[F64, F64 | None, F64, F64 | None, U32 | None, int, int, int, int, F64 | None]
Params = tuple[float, float, float | None, float | None, str]

class Layout:
    @staticmethod
    def from_affine(
        mask: NDArray[np.bool_],
        dims: tuple[int, int, int],
        affine: F64,
        radius_mm: float,
        stride: int,
    ) -> Layout: ...
    @property
    def n_centres(self) -> int: ...
    @property
    def centres(self) -> NDArray[np.int64]: ...
    @property
    def voxel_centre(self) -> NDArray[np.int64]: ...

def extent(domain: Domain, seed: NDArray[np.bool_], weak: NDArray[np.bool_]) -> NDArray[np.uint8]: ...

def ols(
    domain: Domain,
    y: NDArray[np.float32] | NDArray[np.float64],
    rows: NDArray[np.uint64] | None,
    tested: F64 | None,
    confounds: F64 | None,
    params: Params | None,
    tail: str,
    seed: int,
    n_perm: int,
    threads: int,
    extend: list[Stored] | None,
    row_mean: F64 | None = None,
    tick: Callable[[int, int], None] | None = None,
) -> list[Out]: ...
def gls(
    domain: Domain,
    y: NDArray[np.float32] | NDArray[np.float64],
    rows: NDArray[np.uint64] | None,
    tested: F64,
    confounds: F64 | None,
    lam: float,
    kernel: str,
    gram: F64 | None,
    params: Params | None,
    tail: str,
    seed: int,
    n_perm: int,
    threads: int,
    extend: Stored | None,
    row_mean: F64 | None = None,
    tick: Callable[[int, int], None] | None = None,
) -> tuple[Out, F64]: ...
def p_fwe_t(max_t: F64, stat: F64, tail: str) -> F64: ...
def p_fwe_tfce(max_tfce: F64, tfce: F64, tail: str) -> F64: ...
def q_fdr_bh(stat: F64, df: int, tail: str) -> F64: ...
def min_p_value(nulls: list[F64]) -> float: ...
def bca(
    domain: Domain,
    y: NDArray[np.float32] | NDArray[np.float64],
    rows: NDArray[np.uint64] | None,
    tested: F64,
    confounds: F64 | None,
    row_mean: F64,
    layout: Layout,
    n_comp: int,
    lam: float,
    params: Params | None,
    seed: int,
    n_perm: int,
    threads: int,
    extend: tuple[Stored, Stored] | None,
    tick: Callable[[int, int], None] | None = None,
) -> tuple[Out, Out, F64]: ...
def signed_t_z(t: F64, df: float) -> F64: ...
def null_z(null: F64) -> float: ...
def p_adjust_bh(p: F64) -> F64: ...
