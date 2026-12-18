"""`BcaResult.plot`: rows per `type` and `found`, the projections against
NumPy, the colour limits, the outlines, reorientation to RAS, the target
rule and the errors. The figure's data is read, not its pixels."""

import copy
import dataclasses
import sys

import numpy as np
import pytest
from test_bca import AFFINE, ellipsoid, mask_img, scene

import neurostats as ns
from neurostats import _plot
from neurostats.results.results import _fmt_p

pytest.importorskip("plotly")
nib = pytest.importorskip("nibabel")

# The RAS twin of test_bca's AFFINE (x flipped): voxel index i -> world x = 2i - 11.
RAS = np.array([[2.0, 0, 0, -11], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]])
VIEWS = (0, 1, 2)


@pytest.fixture(scope="module")
def r():
    mask = ellipsoid()
    y, x, conf = scene(mask)
    return ns.Volume(y, mask_img(mask, RAS)).bca(ns.Behavior(x, confounds=conf), n_perm=100)


def found(r, names):
    """``r`` with ``found`` set to ``names``."""
    out = copy.copy(r)
    out.__dict__["found"] = list(names)
    return out


def heatmaps(fig):
    return [t for t in fig.data if t.type == "heatmap"]


def contours(fig, colour):
    return [t for t in fig.data if t.type == "contour" and t.line.color == colour]


def row_titles(fig):
    return [a.text.split(" · ")[0] for a in fig.layout.annotations if a.text not in ("coronal", "axial")]


def volume(vec):
    out = np.full(ellipsoid().shape, np.nan)
    out[ellipsoid()] = vec
    return out


def test_rows_per_type(r):
    assert len(row_titles(found(r, ["local"]).plot())) == 1
    assert len(row_titles(found(r, ["shared", "local"]).plot())) == 2
    assert len(row_titles(found(r, ["local"]).plot(type="both"))) == 2
    assert row_titles(found(r, ["local"]).plot(type="shared"))[0].startswith("shared")
    assert row_titles(found(r, []).plot()) == ["no part significant"]


def shown(vol, axis):
    """The NumPy projection of ``vol`` along ``axis``, NaN where a ray holds NaN only, as plotly rows."""
    want = _plot.project(np.nan_to_num(vol), axis)
    want[np.isnan(vol).all(axis=axis)] = np.nan
    return want.T


def test_projection_matches_numpy(r):
    r = found(r, ["local"])
    vol = volume(np.where(r.local.extent > 0, r.local.stat, np.nan))
    hs = heatmaps(r.plot(type="local"))
    assert len(hs) == 3
    for h, axis in zip(hs, VIEWS):
        np.testing.assert_array_equal(np.asarray(h.z, float), shown(vol, axis))
    shared = heatmaps(found(r, ["shared"]).plot(type="shared"))
    for h, axis in zip(shared, VIEWS):
        np.testing.assert_array_equal(np.asarray(h.z, float), shown(volume(r.shared.stat), axis))


def test_shift_only_paints_the_shift_z(r):
    r = found(r, ["shift"])
    z = np.asarray(heatmaps(r.plot())[0].z, float)
    assert (~np.isnan(z)).any()
    assert (z[~np.isnan(z)] == r.shift.z).all()
    assert "whole-brain shift z" in r.plot().layout.annotations[0].text


def test_colour_limits(r):
    hs = heatmaps(found(r, ["shared", "local"]).plot())
    assert len(hs) == 6 and all(h.zmin == -5 and h.zmax == 5 for h in hs)
    assert [h.showscale for h in hs] == [True] + [False] * 5


def test_outline_follows_extent(r):
    assert (r.local.extent == 2).any()
    assert len(contours(found(r, []).plot(type="local"), _plot.LOCAL_LINE)) == 3
    assert contours(found(r, ["local"]).plot(outline=False), _plot.LOCAL_LINE) == []
    none = found(r, ["local"])
    object.__setattr__(none, "local", dataclasses.replace(r.local, extent=np.zeros_like(r.local.extent)))
    assert contours(none.plot(), _plot.LOCAL_LINE) == []


def test_empty_row_has_only_brain_outline(r):
    fig = found(r, ["local"]).plot(type="shared", outline=False)
    assert heatmaps(fig) == [] and len(contours(fig, _plot.BRAIN_LINE)) == 3
    assert row_titles(fig)[0] == f"shared: patterns p = {_fmt_p(r.shared.p)}, " \
                                 f"shift p = {_fmt_p(r.shift.p)}"


def test_left_on_left_with_flipped_x(r):
    # The same data on the LAS grid of test_bca: voxel i of RAS is voxel 11 - i there.
    flip = found(r, ["shared", "local"])
    las = ellipsoid()[::-1]
    idx = np.full(ellipsoid().shape, -1)
    idx[ellipsoid()] = np.arange(ellipsoid().sum())
    order = idx[::-1][las]
    object.__setattr__(flip, "local", dataclasses.replace(
        r.local, stat=r.local.stat[order], extent=r.local.extent[order]))
    object.__setattr__(flip, "shared", dataclasses.replace(r.shared, stat=r.shared.stat[order]))
    want = [np.asarray(h.z, float) for h in heatmaps(found(r, ["shared", "local"]).plot())]
    got = [np.asarray(h.z, float) for h in heatmaps(flip.plot(target=mask_img(las, AFFINE)))]
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)


def test_zero_maps_build(r):
    zero = found(r, ["shared", "local"])
    object.__setattr__(zero, "local", dataclasses.replace(r.local, stat=np.zeros_like(r.local.stat)))
    object.__setattr__(zero, "shared", dataclasses.replace(r.shared, stat=np.zeros_like(r.shared.stat)))
    hs = heatmaps(zero.plot())
    assert len(hs) == 6
    assert all(np.nanmax(np.abs(np.asarray(h.z, float))) == 0 for h in hs)


def test_plot_loaded_needs_target(r, tmp_path):
    r.save(tmp_path / "bca.npz")
    back = ns.BcaResult.load(tmp_path / "bca.npz")
    with pytest.raises(ValueError, match="pass target"):
        back.plot()
    got = heatmaps(back.plot(type="both", target=mask_img(ellipsoid(), RAS)))
    want = heatmaps(r.plot(type="both"))
    assert len(got) == len(want) > 0
    for a, b in zip(got, want):
        np.testing.assert_array_equal(np.asarray(a.z, float), np.asarray(b.z, float))


def test_bad_type_raises(r):
    with pytest.raises(ValueError, match="'significant', 'both', 'shared', 'local'"):
        r.plot(type="global")


def test_plot_without_plotly_raises(r, monkeypatch):
    monkeypatch.setitem(sys.modules, "plotly", None)
    with pytest.raises(ImportError, match=r"neurostats\[plot\]"):
        r.plot()
