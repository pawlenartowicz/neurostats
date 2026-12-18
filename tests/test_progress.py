"""Progress bars: the steps each bar runs over and where it ends, read through
a replacement for ``_progress.make``."""

import contextlib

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
