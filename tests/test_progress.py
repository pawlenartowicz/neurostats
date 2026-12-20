"""Progress bars: the steps each bar runs over and where it ends, read through
a replacement for ``_progress.make``."""

import contextlib
import os
import sys

import numpy as np
import pytest

import neurostats as ns
from neurostats import _progress

nib = pytest.importorskip("nibabel")

AFFINE = np.diag([4.0, 4.0, 4.0, 1.0])


@pytest.fixture
def bars(monkeypatch):
    """Every bar opened, as ``[what, total, [values shown]]``."""
    seen = []

    @contextlib.contextmanager
    def make(total, what):
        seen.append([what, total, []])
        yield seen[-1][2].append

    monkeypatch.setattr(_progress, "make", make)
    return seen


@pytest.fixture
def study(tmp_path):
    imgs = np.random.default_rng(0).random((10, 6, 6, 6))
    for i, v in enumerate(imgs):
        nib.save(nib.Nifti1Image(v, AFFINE), tmp_path / f"sub-{i:03}.nii.gz")
    return tmp_path


def test_files_read_twice_with_mean_above_once_with_mask(bars, study):
    ns.files.volume(study, "sub-<id>", mean_above=0.3)
    ns.files.volume(study, "sub-<id>", mask=nib.Nifti1Image(np.ones((6, 6, 6), np.uint8), AFFINE))
    assert [(w, t, v) for w, t, v in bars] == [("reading maps", 20, list(range(1, 21))),
                                              ("reading maps", 10, list(range(1, 11)))]


def test_draws_end_full_and_one_bar_per_run(bars, study):
    vol = ns.files.volume(study, "sub-<id>", mean_above=0.3)
    beh = ns.Behavior(np.random.default_rng(1).standard_normal(10), ids=vol.ids)
    bars.clear()
    vol.glm(beh).tfce(n_perm=50)
    vol.glm(beh, mean_as_confound=True).fwe(n_perm=50)
    vol.bca(beh, n_perm=50, radius_mm=4.0, stride=1)
    assert [(w, t, v[-1]) for w, t, v in bars] == [("tfce", 1.0, 1.0), ("fwe", 1.0, 1.0), ("bca", 1.0, 1.0)]
    # Every value shown is a fraction of the run.
    assert all(0 <= x <= 1 for _, _, v in bars for x in v)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_an_error_of_the_bar_ends_the_draws(monkeypatch, study, n_jobs):
    vol = ns.files.volume(study, "sub-<id>", mean_above=0.3)
    beh = ns.Behavior(np.random.default_rng(1).standard_normal(10), ids=vol.ids)
    shown = []

    @contextlib.contextmanager
    def make(total, what):
        def show(x):
            shown.append(x)
            if len(shown) == 3:
                raise RuntimeError("the bar broke")
        yield show

    monkeypatch.setattr(_progress, "make", make)
    with pytest.raises(RuntimeError, match="the bar broke"):
        vol.glm(beh).tfce(n_perm=10**7, n_jobs=n_jobs)
    assert 0 < shown[0] < shown[1] < shown[2] < 1


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_bca_bar_runs_over_the_draws_of_both_tests(bars, study, n_jobs):
    vol = ns.files.volume(study, "sub-<id>", mean_above=0.3)
    beh = ns.Behavior(np.random.default_rng(1).standard_normal(10), ids=vol.ids)
    bars.clear()
    vol.bca(beh, n_perm=20000, n_jobs=n_jobs, radius_mm=4.0, stride=1)
    (_, _, shown), = bars
    assert shown == sorted(shown) and shown[-1] == 1
    # The last test starts at the middle of the bar.
    assert any(0.55 < x < 1 for x in shown)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_bar_rises_over_many_short_columns(bars, study, n_jobs):
    vol = ns.files.volume(study, "sub-<id>", mean_above=0.3)
    beh = ns.Behavior(np.random.default_rng(1).standard_normal((10, 400)), ids=vol.ids)
    bars.clear()
    vol.glm(beh).tfce(n_perm=100, n_jobs=n_jobs)
    (_, _, shown), = bars
    # One column takes less than the 50 ms between two values.
    assert any(0.1 < x < 1 for x in shown)


@pytest.mark.skipif(sys.platform != "linux", reason="counts threads in /proc")
def test_one_job_starts_no_thread(monkeypatch, study):
    vol = ns.files.volume(study, "sub-<id>", mean_above=0.3)
    fit = vol.glm(ns.Behavior(np.random.default_rng(1).standard_normal(10), ids=vol.ids))
    threads = lambda: set(os.listdir("/proc/self/task"))  # noqa: E731
    new = []

    @contextlib.contextmanager
    def make(total, what):
        yield lambda x: new.append(threads() - before)

    monkeypatch.setattr(_progress, "make", make)
    before = threads()
    fit.fwe(n_perm=10**5)
    # The last value comes after the draws.
    assert len(new) > 1 and not any(new)
