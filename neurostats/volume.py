"""``Volume``: masked volumetric brain data, one row per subject, and the
methods that test a ``Behavior`` against them."""

from __future__ import annotations

from functools import cached_property

from . import _arrays, _io
from ._arrays import Array
from .behavior import check_ids
from .domain import Domain
from .methods import glm as _glm
from .methods import gls as _gls


class Volume:
    """Volumetric brain data and their space, masked once, with the methods
    that test a ``Behavior`` against them.

    ``data`` and ``space``:

    - a ``Domain`` built from a mask or a volume, and an ``(n, V)`` array:
      used as they are; ``origin`` is ``None``. A ``Domain`` from
      ``from_csr`` or ``from_adjacency`` raises ``ValueError``;
    - a fitted masker and images: ``masker.transform(images)``;
    - a fitted masker and an ``(n, V)`` array: the array as it is;
    - a mask image and images: masked with a nilearn ``NiftiMasker`` built on
      that mask (the only case that imports nilearn);
    - a mask image and an ``(n, V)`` array: the array as it is.

    With a masker or a mask image the ``Domain`` is built from the mask
    (``masker.mask_img_``, or the mask image): a voxel is in the mask when its
    value is non-zero and finite, which is nilearn's rule. Node order is
    C-order over the mask, the column order of ``NiftiMasker.transform``
    (checked against nilearn 0.14.1 in
    ``tests/test_io.py::test_node_order_is_the_column_order_of_niftimasker_transform``).

    A masker is an object with ``transform`` and ``inverse_transform``; it is
    fitted when it also has ``mask_img_``. An image is an object with
    ``affine`` and ``dataobj``. Images as ``data`` are one image, one file
    name, or a list of them: whatever the masker's ``transform`` takes and
    turns into ``(n, V)``. An array is 2-D, one row per subject and one
    column per node. A C-contiguous float32 or float64 array (a NumPy memory
    map too) is kept as it is, with no copy, and read in place by every
    method; anything else is converted to float64.

    ``conn``: 6, 18 or 26, the voxel connectivity of the ``Domain`` built
    from a masker or a mask image; ``None`` is 6. It must be left as ``None``
    with a ``Domain``.

    ``ids``: one string or integer per row, no duplicates and none missing.
    Rows pair with the rows of a ``Behavior``:

    - both have ids: the behaviour is put in the order of the brain rows. A
      brain row whose id is not in the behaviour is left out like a row with
      a missing value; behaviour rows with no brain row are not used; one
      ``UserWarning`` gives both counts. No common id raises ``ValueError``.
    - only one has ids: ``ValueError``, so rows are never paired by position
      when ids were given.
    - neither has ids: row ``i`` of one is row ``i`` of the other. Only full
      pairs are used: when one side has more rows, its extra rows are left
      out, with the same ``UserWarning``.

    ``neurostats.check_data(volume, behavior)`` reports the pairing before
    any fit.

    Attributes:

    - ``y``: the ``(n, V)`` brain data, as given (no NaN handling);
    - ``domain``: the ``Domain``;
    - ``origin``: the masker or mask image given as ``space``, or ``None``;
    - ``ids``: the ids as a list, or ``None``;
    - ``n``, ``n_nodes``: the number of rows and of nodes;
    - ``mean``: ``(n,)`` float64, each row's mean over all ``V`` nodes,
      computed in float64 when first read and kept;
    - ``background_map``: ``(V,)`` float64, each node's mean over the rows,
      kept the same way: the background of ``Results.view``.

    ``mean`` and other values derived from ``y`` are computed once and kept.
    Changing ``y`` in place after construction makes them wrong; this is not
    checked.

    Raises ``ValueError`` for images with no ``space`` or with a ``Domain``,
    a masker that is not fitted, a masker whose ``mask_img_`` is not an image
    (a surface masker), a ``space`` of another kind, a mask that is not 3-D,
    data that are not ``(n, V)``, and bad ``ids``.

    Methods ``glm``, ``one_sample``, ``gls`` and ``ridge``
    return a ``Fit``; inference runs after it (``fit.tfce()``,
    ``fit.fwe()``, ``fit.fdr()``). ``mean_test`` returns ``Results`` and
    ``bca`` a ``BcaResult``, with their draws run.

    In every method the score and the confounds come from ``behavior``. A
    row with a missing score or confound is left out, with a ``UserWarning``
    that states how many; ``Fit.rows`` holds the rows used, and those rows of
    the data are read without a copy. A confound column that is a
    combination of earlier ones is dropped, and so is a constant column when
    a score is tested. Every problem with the data or the design raises
    ``ValueError`` when the fit is made.
    """

    def __init__(self, data, space, *, conn: int | None = None, ids=None):
        if isinstance(space, Domain) and space.shape is None:
            raise ValueError("a Domain from a graph (from_csr, from_adjacency) has no voxel grid; "
                             "Volume takes a Domain from from_mask or from_volume")
        self.y, self.domain, self.origin = _io.masked(data, space, conn)
        self.ids = check_ids(ids, self.y.shape[0], "Volume")
        # Gram matrices of the data, one per set of rows and confounds.
        self._gram: dict = {}

    @property
    def n(self) -> int:
        return self.y.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.domain.n_nodes

    @cached_property
    def mean(self) -> Array:
        return _arrays.row_mean(self.y)

    @cached_property
    def background_map(self) -> Array:
        return _arrays.column_mean(self.y)

    @cached_property
    def _mean_domain(self) -> Domain:
        """One node and no edges: the domain of ``mean_test``."""
        return Domain.from_csr([0, 0], [])

    def __repr__(self) -> str:
        return f"Volume(n={self.n}, n_nodes={self.n_nodes}, origin={type(self.origin).__name__})"

    def glm(self, behavior, *, mean_as_confound: bool = False):
        """One linear model per node: the t map of the score. Returns a
        ``Fit``.

        Model: ``brain ~ score + confounds + intercept``, the same design at
        every node; the statistic is the t of the score. The t is
        ``b * sqrt((n - q - 1) / (1 - b**2))``, with ``b`` the dot product of
        the node's residualised unit-length data and the draw's
        ``z_b / norm(z_b)``, and ``q`` the number of nuisance columns (the
        confounds kept, plus the intercept). For the unpermuted data this is
        the ordinary least-squares t. A node with no residual variance is a
        perfect fit and gets ``t = ±inf`` by the sign of ``b``.
        ``df = n_used - q - 1 = n_used - rank([1, confounds, score])``:
        ``n_used - 2`` without confounds.

        Draws: with ``Q`` the orthonormal basis of ``[1, confounds]``,
        ``e = y - Q Q'y`` is the part of the score ``y`` outside that span;
        draw ``b`` uses ``z_b = (I - Q Q') e[perm_b]``, and the brain data
        stay fixed (the Smith method; Winkler et al. 2014, NeuroImage
        92:381). A draw with ``z_b`` in that span is a failed draw: its map is
        NaN, counted in ``Results.failed`` and as extreme in every p. Draw 0
        is the data as observed; draw ``b >= 1`` is permutation ``b`` of
        ``gen_resample_indices`` of the Rust crate commonstats over the rows
        used, so every method with the same seed, ``n_perm`` and rows draws
        the same shuffles.

        ``mean_as_confound=True``: each row's mean over the brain
        (``vol.mean`` over the rows used) is one more confound, and it is
        tested on the same draws. The statistic is the t of the score in
        ``brain ~ score + confounds + mean + intercept``, so the observed map
        equals the map of ``Behavior(score, confounds=np.c_[Z, vol.mean])``,
        and ``df`` and ``n_nuisance`` count the mean. The draws are those of
        the fit without the option: ``e`` is the residual against
        ``[1, confounds]``, and ``g``, the mean residualised against ``Q`` at
        unit norm, is projected out of each ``z_b`` and of the data. So they
        are the draws of ``glm``, ``mean_test`` and ``bca`` for the same seed,
        ``n_perm`` and rows. ``Results.mean`` holds
        ``vol.mean_test(behavior)`` on those draws, reported alone;
        ``min_p_value([res.tfce, res.mean.fwe])`` combines them exactly.
        Passing ``vol.mean`` as a confound instead gives the same observed map
        but shuffles the residual against ``[1, confounds, mean]``: other
        draws, which do not combine with ``mean_test``. A mean in the span of
        the intercept and the confounds raises ``ValueError``, as do rows that
        are each centred or z-scored, whose means are rounding noise (the mean
        is judged against the largest norm of a data column, the rule of
        ``bca``). With ``False`` nothing changes and ``settings`` has no
        ``mean_as_confound`` key. It takes one score: a 2-D score raises
        ``ValueError``. Checked: the observed map against least squares with
        the mean as a design column and against nilearn ``permuted_ols`` with
        ``vol.mean`` in ``confounding_vars``
        (``tests/test_mean_as_confound.py``); each draw against a direct fit
        (``tests/ols_oracle.rs::mean_last_draws_match_per_draw_fits``).

        A ``Behavior`` with a 2-D score of shape ``(n, k)`` tests ``k``
        scores: ``fit.stat`` is ``(k, V)`` and inference returns a list of
        ``k`` ``Results`` in column order; ``(n, 1)`` gives a list of one.
        Column ``j`` is fitted as ``brain ~ score[:, j] + confounds +
        intercept``: the other columns are not confounds of it. A row with a
        missing value in any column of the score or in the confounds is left
        out of every column, so all results have the same ``rows``. Result
        ``j`` equals the fit of column ``j`` alone bit for bit, and every
        column gets the same shuffle per draw. FWE is per score: the null of
        column ``j`` is the per-draw maximum over the nodes of its own map,
        with no correction across scores; ``min_p_value`` of their tests
        gives one whole-brain p across the ``k`` scores. Errors of any
        column are raised before any draw and name the column.

        Checked against nilearn 0.14.1 ``permuted_ols(..., tfce=True)``: under
        ``params="nilearn"`` the t map and the TFCE map agree to a relative
        1e-10, and ``tfce.p_fwe`` and ``fwe.p_fwe`` (nilearn's
        ``logp_max_tfce`` and ``logp_max_t``) agree within the 4-sigma Monte
        Carlo band of two runs
        (``tests/test_glm.py::test_matches_nilearn_permuted_ols``). With two
        scores the same holds per column against ``permuted_ols`` with an
        ``(n, 2)`` ``tested_vars``
        (``tests/test_glm.py::test_two_columns_match_nilearn_permuted_ols``).
        nilearn's ``n_perm`` does not count the unpermuted data, so
        ``n_perm=B`` here corresponds to ``n_perm=B - 1`` there. The engine's
        t is checked against one normal-equations fit per node and per draw
        (``tests/ols_oracle.rs::o3_draw_statistics_match_per_draw_fits``),
        and its max-t null against a naive loop over those fits
        (``tests/ols_oracle.rs::o4_inference_matches_a_naive_loop``).
        """
        return _glm.glm(self, behavior, mean_as_confound)

    def one_sample(self, behavior=None):
        """One linear model per node, testing its intercept: the one-sample
        test. Returns a ``Fit``.

        ``behavior``: ``None``, or a ``Behavior`` with confounds only; a
        ``Behavior`` with a score raises ``ValueError``, so a score is never
        ignored.

        Model: ``brain ~ intercept + confounds``; the statistic is the t of
        the intercept, which without confounds is the one-sample t
        ``mean / sqrt(var / n)`` with ``ddof = 1``. The t is
        ``b * sqrt((n - q - 1) / (1 - b**2 - a2))``, with ``b`` the dot
        product of the node's residualised unit-length data and the
        residualised, sign-flipped intercept column, ``a2`` the part of the
        node's variance the sign-flipped nuisance columns take in that draw,
        and ``q`` the confounds kept.
        ``df = n_used - q - 1 = n_used - rank([1, confounds])``:
        ``n_used - 1`` without confounds. A constant confound makes the
        tested intercept degenerate and raises ``ValueError``.

        Draws: the rows are sign-flipped (``gen_sign_flips`` of the Rust
        crate commonstats). When ``2**n_used <= n_perm`` every one of the
        ``2**n_used`` sign patterns is enumerated instead, and
        ``Results.n_perm`` is ``2**n_used``; such a null is complete and
        ``extend`` cannot continue it, nor continue a random null into an
        enumeration. Draw 0 is the data as observed. Sign flips are another
        family of draws than the permutations of every other method, so
        ``min_p_value`` does not combine a one-sample test with them.

        Checked against nilearn 0.14.1 ``permuted_ols`` with a column of ones
        as the tested variable
        (``tests/test_glm.py::test_matches_nilearn_permuted_ols``, the
        intercept cases) and against MNE-Python 1.12.1 for the enumeration
        (``tests/perm_oracle.rs::g5_exact_enumeration_matches_mne``).
        """
        return _glm.one_sample(self, behavior)

    def mean_test(self, behavior, *, n_perm: int = 5000, tail: str = "two_sided", seed: int = 2809,
                  n_jobs: int = 1, extend=None):
        """Each row's mean over the brain tested against the score by
        permutation: one whole-brain p, no map. Returns ``Results``; the
        arguments are those of ``Fit.fwe``.

        Model: ``vol.mean ~ score + confounds + intercept``; the statistic is
        the t of the score. It is the engine of :meth:`glm` on one node whose
        data are ``vol.mean`` over the rows used, so ``stat``,
        ``fwe.p_fwe`` and ``fdr.q`` have one value, ``fwe.p`` is
        ``fwe.p_fwe[0]``, the plain permutation p of the score (on one node
        the max-t null is the null of the node), and ``fwe.null`` holds the
        tested t quantity of each draw.
        ``df = n_used - rank([1, confounds, score])``. Without confounds the
        test is that of ``|r|``, the correlation of the score with the row
        mean, which is monotone in ``|t|``.

        Draws: those of :meth:`glm` for the same seed, ``n_perm`` and rows, so
        ``min_p_value([vol.glm(b).tfce().tfce, vol.mean_test(b).fwe])``
        combines them exactly.

        ``Results.to_nilearn`` refuses a mean test: there is no map.

        Checked: the t against ``scipy.stats.linregress`` and least squares
        (``tests/test_mean_test.py``); the draws against :meth:`glm` on a
        one-node ``Volume`` of ``vol.mean``
        (``tests/test_mean_test.py::test_mean_test_shares_draws_with_glm``).
        """
        return _glm.mean_test(self, behavior, n_perm, tail, seed, n_jobs, extend)

    def gls(self, behavior, *, lam: float | None = None, mean_as_confound: bool = False):
        """The GLS t map of the score: each node's association with the score,
        with the subjects weighted by their whole-brain similarity. Returns a
        ``Fit``.

        Statistic: ``Q`` the orthonormal basis of ``[1, confounds]``, ``d_j``
        node ``j`` residualised against ``Q`` and scaled to unit length,
        ``G = D D'`` the subject Gram matrix of those columns,
        ``M = inv(G + lam I)``, ``z`` the residualised (shuffled) score.
        ``r_j = z'M d_j / sqrt(z'M z * d_j'M d_j)``, the correlation of ``z``
        and ``d_j`` in the inner product of ``M``, and
        ``t_j = r_j * sqrt(df / (1 - r_j**2))``. A node with no variance left
        after the confounds gets ``t = 0``; a node with ``1 - r_j**2`` at
        rounding level is a perfect fit and gets ``t = ±inf`` by the sign of
        ``r_j``. ``df = n_used - rank([1, confounds]) - 1``: ``n_used - 2``
        without confounds. Without confounds ``sqrt(n_used - 1) * r_j`` is the
        Wald Z of OSCA ``--moa`` (Couvy-Duchesne et al. 2022, J Med Imaging
        9:052404; Zhang et al. 2019, Genome Biol 20:107) with
        ``cov(y) = kappa (G + lam I)``, ``kappa`` the REML scale at ``lam``.

        ``lam``: the ``lam`` of ``G + lam I``, a finite number ``> 0``;
        ``None`` (the default) is ``n_nodes / n_used``. It is fixed for the
        fit, not estimated, and ``settings["lam"]`` holds the value used.

        Draws: the scheme of :meth:`glm`, ``e = y - Q Q'y``; draw ``b`` takes
        ``z = (I - Q Q') e[perm_b]`` with the permutation ``perm_b`` of
        :meth:`glm` for the same seed, ``n_perm`` and rows, so
        ``min_p_value`` combines its tests with those of ``glm``, ``ridge``
        and ``mean_test`` on the same draws. A draw whose shuffled score lies
        in the span of ``[1, confounds]`` (a binary score and a binary
        confound can do that) is a failed draw: its map is NaN (a node with
        no variance left stays 0), counted in ``Results.failed`` and as
        extreme in every p.

        ``fdr.q`` uses the Student-t p of ``stat`` with ``df``. That p is a
        convention here: the null of the GLS ``t`` is not exactly Student t.
        The permutation p-values are the test.

        ``G`` is built from the data once per set of rows and confounds and
        kept on the ``Volume``; ``gls`` and ``ridge`` fits on the same rows
        and confounds reuse it, whatever ``lam``.

        ``mean_as_confound``: as for :meth:`glm`. The row mean is projected
        out of every ``d_j`` before ``G`` is built, ``df`` counts it, and
        ``Results.mean`` holds the mean test on the same draws.

        Checked in the Rust crate against a dense computation with
        ``inv(G + lam I)``, per draw, and against OSCA's ``b / se`` written
        out (``tests/gls_oracle.rs``); the observed ``t`` against NumPy here
        (``tests/test_gls.py``).
        """
        return _gls.gls(self, behavior, lam, mean_as_confound)

    def ridge(self, behavior, *, lam: float | None = None, mean_as_confound: bool = False):
        """The ridge t map of the score: the outputs of :meth:`gls`, with
        another statistic from the same ``M``. Returns a ``Fit``.

        Statistic: with ``Q``, ``d_j``, ``G``, ``M`` and ``z`` as in
        :meth:`gls`, ``r_j = z'M d_j / (||z|| * ||M d_j||)``, the correlation
        of ``z`` with ``M d_j``, and ``t_j = r_j * sqrt(df / (1 - r_j**2))``
        with ``df`` as in :meth:`gls`. ``lam``, ``mean_as_confound``, the
        draws, the zero maps, the convention status of ``fdr.q`` and the cache
        of ``G`` are those of :meth:`gls`; ``method`` is ``"ridge"``, so a ``ridge`` result does not
        ``extend`` a ``gls`` one.

        Checked as :meth:`gls` (``tests/gls_oracle.rs``,
        ``tests/test_gls.py``).
        """
        return _gls.ridge(self, behavior, lam, mean_as_confound)

    def bca(self, behavior, *, radius_mm: float = 6.0, stride: int = 2, n_comp: int = 5,
            lam: float | None = None, params="exact", seed: int = 2809, n_perm: int = 5000,
            n_jobs: int = 1, extend=None):
        """BCA (brain component analysis): the score tested against the brain
        in three parts on the same draws, and which part carries the effect.
        Returns a ``BcaResult`` directly: its p-values need the draws.

        The three tests, each a ``BcaTest`` of the result:

        - ``shift``, a shift of the whole brain: :meth:`mean_test`,
          two-sided.
        - ``shared``, brain-wide shared patterns beyond that shift: with
          ``d_v`` each voxel residualised against the confounds and the
          intercept, the row mean projected out and unit norm, and
          ``G = D D' = U diag(e) U'``, the map is the correlation of the
          score and ``d_v`` in the inner product of ``G (G + lam I)^-1``
          (weights ``e / (e + lam)`` on every component), as a t with
          ``df = n_used - q - 2``. Per-draw statistic: the sum over voxels of
          ``t**2 / df``. No direction: run two-sided.
        - ``local``, a local effect, by a searchlight on the same demeaned
          data: sphere centres every ``stride`` voxels per axis; per centre,
          the top ``n_comp`` principal components of the mask voxels within
          ``radius_mm`` (world mm); ``R^2`` of the score (residualised the
          same way) on them, as the one-sided normal z of its F upper tail p
          with ``n_comp`` and ``n_used - q - 1 - n_comp`` df. TFCE of that
          map over the centre grid (6 neighbours) under ``params``, positive
          tail. Per-draw statistic: the max TFCE.

        Draws: those of :meth:`glm` for the same seed, ``n_perm`` and rows,
        shared by the three tests, so ``BcaResult.p`` is ``min_p_value`` of
        the three, and each combines with other methods' tests.

        ``radius_mm``: sphere radius, 6 mm. ``stride``: centres every
        ``stride`` voxels, 2 (1 = every voxel). ``n_comp``: components per
        sphere (default 5), at most ``n_used - q - 2``. ``lam``: the
        shared-patterns ``lam``, ``None`` for ``n_nodes / n_used``.
        ``params``, ``seed``, ``n_perm``, ``n_jobs``: as for ``Fit.tfce``.
        ``extend`` is an earlier ``BcaResult`` of the same settings.

        Memory: the components of every centre are kept for the run,
        ``n_centres * n_comp * n_used`` float64 (about 1 GB for 26,000
        centres, 5 components and 926 subjects).

        The ``Volume`` must come from a fitted masker or a mask image: the
        spheres need the affine. Every check runs before any draw.

        Checked in the Rust crate against NumPy and SciPy
        (``tests/bca_oracle.rs::patterns_matches_numpy``,
        ``::searchlight_matches_numpy``, the draws in
        ``::bca_draw_is_the_observed_draw_of_the_shuffled_behaviour``); here
        the combination, the voxel maps, the extent map, ``extend``, saving
        and the print (``tests/test_bca.py``).
        """
        from .methods import bca as _bca

        return _bca.run(self, behavior, radius_mm=radius_mm, stride=stride, n_comp=n_comp, lam=lam,
                        params=params, seed=seed, n_perm=n_perm, n_jobs=n_jobs, extend=extend)
