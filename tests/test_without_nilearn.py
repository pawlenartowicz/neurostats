import subprocess
import sys

import pytest

# Run in a fresh interpreter where `import nilearn` fails, as it does in an
# environment that does not have it installed.
CODE = """
import sys
sys.modules["nilearn"] = None
import numpy as np
import neurostats as ns

assert "nibabel" not in sys.modules
dom = ns.Domain.from_mask(np.ones((3, 3, 2), dtype=bool))
stat = np.arange(18, dtype=float) - 6.0
grid = {"weighting": "mne", "start": 0.0, "step": 0.5}
for params in ("exact", "nilearn", grid):
    for tail in ("positive", "negative", "two_sided"):
        assert ns.tfce(stat, dom, params=params, tail=tail).shape == (18,)
ns.grid_and_weights(3.0, {"weighting": "smith_nichols", "start": 0.0, "step": 0.5})
rng = np.random.default_rng(0)
y = rng.standard_normal((8, 18))
vol = ns.Volume(y, dom)
assert vol.y is y and vol.domain is dom and vol.origin is None
x = rng.standard_normal(8)
r = vol.glm(ns.Behavior(x, confounds=rng.standard_normal((8, 1)))).tfce(n_perm=20)
vol.one_sample().tfce(params="nilearn", tail="positive", n_perm=20)
m = vol.mean_test(ns.Behavior(x), n_perm=20)
assert ns.min_p_value([vol.glm(ns.Behavior(x)).fwe(n_perm=20).fwe, m.fwe]) <= 1
assert len(ns.summary([r, m])) == 2
r.save(sys.argv[1])
back = ns.Results.load(sys.argv[1])
assert back.n_perm == 20 and back.origin is None
try:
    r.to_nilearn()
except ValueError:
    pass
else:
    raise AssertionError("a result with no origin was turned into images without a target")
print("ok")
"""


def test_plain_array_paths_run_without_nilearn(tmp_path):
    r = subprocess.run([sys.executable, "-c", CODE, str(tmp_path / "result.npz")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"


# Run in a fresh interpreter where `import nilearn` fails. nibabel alone
# supplies the images.
WITHOUT_NILEARN = """
import sys
sys.modules["nilearn"] = None
import nibabel as nib
import numpy as np
import neurostats as ns

rng = np.random.default_rng(0)
mask = rng.random((4, 3, 3)) < 0.7
mask_img = nib.Nifti1Image(mask.astype(np.uint8), np.eye(4))
vols = rng.standard_normal((8, 4, 3, 3))
y = vols[:, mask]


class Masker:
    # Not a nilearn class: recognised by its attributes alone.
    mask_img_ = mask_img
    calls = []

    def transform(self, imgs):
        self.calls.append("transform")
        return np.stack([np.asarray(img.dataobj)[mask] for img in imgs])

    def inverse_transform(self, vec):
        self.calls.append("inverse_transform")
        vol = np.zeros(mask.shape)
        vol[mask] = vec
        return nib.Nifti1Image(vol, np.eye(4))


imgs = [nib.Nifti1Image(v, np.eye(4)) for v in vols]
x = rng.standard_normal(8)
kw = dict(seed=1, n_perm=20)
beh = ns.Behavior(x)
want = ns.Volume(y, ns.Domain.from_mask(mask)).glm(beh).tfce(**kw)
for data, space in ((y, mask_img), (y, Masker()), (imgs, Masker())):
    res = ns.Volume(data, space).glm(beh).tfce(**kw)
    assert np.array_equal(res.tfce.map, want.tfce.map) and np.array_equal(res.tfce.p_fwe, want.tfce.p_fwe)
    out = res.to_nilearn()
    assert np.array_equal(np.asarray(out["tfce"].dataobj)[mask], want.tfce.map)
# Masking and unmasking are the masker's own: one transform for the images,
# one inverse_transform for each of the five maps.
assert Masker.calls == ["inverse_transform"] * 5 + ["transform"] + ["inverse_transform"] * 5
# Masking images through a bare mask image is the one step that needs nilearn.
try:
    ns.Volume(imgs, mask_img)
except ImportError:
    print("ok")
"""


def test_nilearn_is_imported_only_to_mask_images_through_a_mask_image():
    pytest.importorskip("nibabel")
    r = subprocess.run([sys.executable, "-c", WITHOUT_NILEARN], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"
