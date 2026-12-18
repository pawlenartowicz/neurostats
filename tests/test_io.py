"""`Volume` construction and `Results.to_nilearn` against nilearn itself:
node order against `NiftiMasker.transform`, images against
`NiftiMasker.inverse_transform`, the same result from images and from plain
arrays, every kind of input, and every refusal."""

import dataclasses

import numpy as np
import pytest
from test_glm import assert_same

import neurostats as ns

pytest.importorskip("nilearn")
import nibabel as nib  # noqa: E402
from nilearn.maskers import NiftiMasker, SurfaceMasker  # noqa: E402
from nilearn.surface import InMemoryMesh, PolyMesh, SurfaceImage  # noqa: E402

# nilearn 0.14 warns on every `transform` of a masker left at its default
# `standardize=False`; the warning is about a renamed option value.
pytestmark = pytest.mark.filterwarnings("ignore:boolean values for 'standardize':FutureWarning")

SHAPE = (6, 5, 4)
N = 12
KEYS = ("t", "logp_max_t", "logq_fdr", "tfce", "logp_max_tfce")


def data_of(img):
    return np.asarray(img.dataobj)


@dataclasses.dataclass
class Scene:
    mask: np.ndarray  # (6, 5, 4) bool
    affine: np.ndarray
    mask_img: nib.Nifti1Image  # uint8
    masker: NiftiMasker  # fitted on mask_img
    vols: np.ndarray  # (N, 6, 5, 4) float32
    imgs: list  # N 3-D images
    y: np.ndarray  # (N, V) float32, the in-mask voxels in C-order
    x: np.ndarray  # the behaviour


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(20261014)
    mask = rng.random(SHAPE) < 0.7
    affine = np.diag([2.0, 2.0, 2.5, 1.0])
    affine[:3, 3] = [-6.0, 4.0, 1.5]
    mask_img = nib.Nifti1Image(mask.astype(np.uint8), affine)
    x = rng.standard_normal(N)
    vols = rng.standard_normal((N, *SHAPE)).astype(np.float32)
    vols[:, :3] += 0.9 * x[:, None, None, None].astype(np.float32)
    imgs = [nib.Nifti1Image(v, affine) for v in vols]
    return Scene(mask, affine, mask_img, NiftiMasker(mask_img=mask_img).fit(), vols, imgs,
                 np.ascontiguousarray(vols[:, mask]), x)


def run(data, space=None, *, conn=None, x, confounds=None, tfce=True, extend=None, n_perm=40, **kw):
    fit = ns.Volume(data, space, conn=conn).glm(ns.Behavior(x, confounds=confounds))
    if tfce:
        return fit.tfce(seed=3, n_perm=n_perm, extend=extend, **kw)
    return fit.fwe(seed=3, n_perm=n_perm, extend=extend, **kw)


def maps_of(res):
    """The node vectors behind the keys of `to_nilearn`."""
    return {
        "t": res.stat,
        "logp_max_t": -np.log10(res.fwe.p_fwe),
        "logq_fdr": -np.log10(res.fdr.q),
        "tfce": res.tfce.map,
        "logp_max_tfce": -np.log10(res.tfce.p_fwe),
    }


# --- Volume -------------------------------------------------------------


def test_node_order_is_the_column_order_of_niftimasker_transform(scene, tmp_path):
    s = scene
    names = []
    for i, img in enumerate(s.imgs):
        names.append(str(tmp_path / f"subject{i:02d}.nii.gz"))
        img.to_filename(names[-1])
    forms = {
        "a list of 3-D images": s.imgs,
        "one 4-D image": nib.Nifti1Image(np.moveaxis(s.vols, 0, -1), s.affine),
        "a list of file names": names,
        "a tuple of paths": tuple(tmp_path / f"subject{i:02d}.nii.gz" for i in range(N)),
    }
    for label, images in forms.items():
        vol = ns.Volume(images, s.masker)
        want = s.masker.transform(images)
        np.testing.assert_array_equal(vol.y, want, err_msg=label)
        # numpy's own C-order over the mask, stated without nilearn.
        np.testing.assert_array_equal(vol.y, s.y, err_msg=label)
        assert vol.y.shape == (N, int(s.mask.sum())) and vol.origin is s.masker
        assert vol.n == N and vol.n_nodes == int(s.mask.sum()) == s.masker.n_elements_
        np.testing.assert_array_equal(vol.domain.mask, s.mask)


@pytest.mark.parametrize(
    ("kwargs", "calls"),
    [({}, 3), ({"standardize": "zscore_sample"}, 1), ({"runs": np.repeat([0, 1], [6, N - 6])}, 1)],
)
def test_images_are_masked_in_batches_only_without_cleaning(scene, monkeypatch, kwargs, calls):
    # Batches of 5 over 12 images: 3 transform calls with the same rows as one
    # call. A masker that cleans across the images keeps the one call.
    from neurostats import _io

    monkeypatch.setattr(_io, "_BATCH", 5)
    masker = NiftiMasker(mask_img=scene.mask_img, **kwargs).fit()
    want = masker.transform(scene.imgs)
    seen = []
    transform = masker.transform
    monkeypatch.setattr(masker, "transform", lambda d: seen.append(len(d)) or transform(d))
    np.testing.assert_array_equal(ns.Volume(scene.imgs, masker).y, want)
    assert len(seen) == calls and sum(seen) == N


def test_conn_builds_the_domain_and_none_is_6(scene):
    s = scene
    for space in (s.masker, s.mask_img):
        assert ns.Volume(s.y, space).domain.n_edges == ns.Domain.from_mask(s.mask, conn=6).n_edges
        for conn in (6, 18, 26):
            got = ns.Volume(s.y, space, conn=conn).domain
            assert got.n_edges == ns.Domain.from_mask(s.mask, conn=conn).n_edges
    # The connectivity reaches the inference: 26 is not 6.
    six = run(s.imgs, s.masker, x=s.x)
    assert_same(six, run(s.imgs, s.masker, x=s.x, conn=6))
    assert not np.array_equal(six.tfce.map, run(s.imgs, s.masker, x=s.x, conn=26).tfce.map)


def test_every_kind_of_space_and_data(scene, tmp_path):
    s = scene
    dom = ns.Domain.from_mask(s.mask)
    # A Domain and an array: both used as they are.
    vol = ns.Volume(s.y, dom)
    assert vol.y is s.y and vol.domain is dom and vol.origin is None
    # A masker or a mask image and an array: the array as it is, a memory map
    # included.
    np.save(tmp_path / "y.npy", s.y)
    mapped = np.load(tmp_path / "y.npy", mmap_mode="r")
    for space in (s.masker, s.mask_img):
        vol = ns.Volume(s.y, space)
        assert vol.y is s.y and vol.origin is space
        np.testing.assert_array_equal(vol.domain.mask, s.mask)
        assert ns.Volume(mapped, space).y is mapped
    # A mask image and images: what a NiftiMasker built on the mask returns.
    vol = ns.Volume(s.imgs, s.mask_img)
    np.testing.assert_array_equal(vol.y, NiftiMasker(mask_img=s.mask_img).fit().transform(s.imgs))
    assert vol.origin is s.mask_img
    # An array in another layout is converted, as with a Domain.
    np.testing.assert_array_equal(ns.Volume(np.asfortranarray(s.y).tolist(), s.masker).y, s.y)


@pytest.mark.filterwarnings("ignore:Non-finite values detected:UserWarning")
def test_a_mask_that_is_not_zeros_and_ones_selects_nilearns_voxels(scene):
    s = scene
    values = np.where(s.mask, 255.0, 0.0).astype(np.float32)
    in_mask = np.argwhere(s.mask)
    values[tuple(in_mask[0])] = np.nan  # nilearn reads a non-finite voxel as outside
    values[tuple(in_mask[1])] = -3.0

    def odd_img():
        # nilearn sets the non-finite voxels of a mask image it is given to 0,
        # in place, so every use gets an image of its own.
        return nib.Nifti1Image(values.copy(), s.affine)

    masker = NiftiMasker(mask_img=odd_img()).fit()
    want = masker.transform(s.imgs)
    assert want.shape[1] == int(s.mask.sum()) - 1
    for space, data in ((odd_img(), s.imgs), (odd_img(), want), (masker, s.imgs)):
        vol = ns.Volume(data, space)
        np.testing.assert_array_equal(vol.y, want)
        np.testing.assert_array_equal(vol.domain.mask, data_of(masker.mask_img_) != 0)


@pytest.mark.filterwarnings("ignore:Non-finite values detected:UserWarning")
def test_masking_through_a_mask_image_leaves_the_callers_image_alone(scene):
    s = scene
    values = np.where(s.mask, 1.0, 0.0).astype(np.float32)
    in_mask = np.argwhere(s.mask)
    values[tuple(in_mask[0])] = np.nan
    values[tuple(in_mask[1])] = np.inf
    mask_img = nib.Nifti1Image(values, s.affine)
    before = data_of(mask_img).copy()
    vol = ns.Volume(s.imgs, mask_img)
    np.testing.assert_array_equal(data_of(mask_img), before)
    assert not np.isfinite(data_of(mask_img)).all()
    fresh = ns.Volume(s.imgs, nib.Nifti1Image(values.copy(), s.affine))
    np.testing.assert_array_equal(vol.y, fresh.y)
    np.testing.assert_array_equal(vol.domain.mask, fresh.domain.mask)


def test_same_result_from_images_and_from_arrays(scene):
    s = scene
    kw = dict(x=s.x, confounds=np.cos(np.arange(N))[:, None], params="nilearn")
    for space in (s.masker, s.mask_img):
        straight = run(s.imgs, space, **kw)
        masked = ns.Volume(s.imgs, space, conn=6)
        plain = run(masked.y, ns.Domain.from_mask(s.mask, conn=6), **kw)
        assert_same(straight, plain)
        assert straight.origin is space and plain.origin is None
    assert_same(straight, run(s.y, s.masker, **kw))
    # A null continues across the forms: the origin is that of the last call.
    longer = run(s.imgs, s.masker, **kw, n_perm=70, extend=plain)
    assert longer.n_perm == 70 and longer.origin is s.masker


# --- what Volume refuses ------------------------------------------------


def surface_masker():
    coords = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    mesh = PolyMesh(left=InMemoryMesh(coords, faces), right=InMemoryMesh(coords, faces))
    mask = SurfaceImage(mesh, {"left": np.ones(4, dtype=bool), "right": np.ones(4, dtype=bool)})
    return SurfaceMasker(mask_img=mask).fit()


def test_volume_refusals(scene):
    s = scene
    dom = ns.Domain.from_mask(s.mask)
    v = dom.n_nodes
    refused = [
        # Images with no space, and with a space that cannot mask them.
        ((s.imgs, None), {}, "images need a space"),
        ((s.imgs[0], None), {}, "images need a space"),
        (("subject.nii.gz", None), {}, "images need a space"),
        ((s.imgs, dom), {}, "images need a fitted masker or a mask image"),
        # A masker that is not fitted, with images and with an array.
        ((s.imgs, NiftiMasker(mask_img=s.mask_img)), {}, "not fitted"),
        ((s.y, NiftiMasker(mask_img=s.mask_img)), {}, "not fitted"),
        # A masker whose mask is not an image.
        ((np.zeros((N, 8)), surface_masker()), {}, "mask_img_ is not an image"),
        # A space of no known kind.
        ((s.y, "mask.nii.gz"), {}, "space must be a Domain, a fitted masker or a mask image"),
        # An array whose second dimension is not the number of in-mask voxels.
        ((s.y[:, :-1], s.masker), {}, rf"data must have shape \(n, {v}\)"),
        ((s.y[:, :-1], s.mask_img), {}, rf"data must have shape \(n, {v}\)"),
        ((s.vols, s.masker), {}, rf"data must have shape \(n, {v}\)"),
        # One 3-D image is masked to one vector, not to one row per subject.
        ((s.imgs[0], s.masker), {}, rf"data must have shape \(n, {v}\), got \({v},\)"),
        # conn.
        ((s.y, s.masker), dict(conn=7), "conn must be one of"),
        ((s.imgs, s.mask_img), dict(conn=0), "conn must be one of"),
        # A mask image that is not 3-D.
        ((s.y, nib.Nifti1Image(np.stack([s.mask] * 2, -1).astype(np.uint8), s.affine)), {},
         "mask must be 3-D"),
    ]
    for (data, space), kw, match in refused:
        with pytest.raises(ValueError, match=match):
            ns.Volume(data, space, **kw)
    # A trailing mask axis of length 1 is dropped, as NiftiMasker does.
    one = nib.Nifti1Image(s.mask.astype(np.uint8)[..., None], s.affine)
    np.testing.assert_array_equal(ns.Volume(s.y, one).domain.mask, s.mask)
    # A list of one image is one row.
    assert ns.Volume(s.imgs[:1], s.masker).y.shape == (1, v)


# --- to_nilearn ------------------------------------------------------------


def test_to_nilearn_equals_inverse_transform(scene):
    s = scene
    res = run(s.imgs, s.masker, x=s.x)
    out = res.to_nilearn()
    assert tuple(out) == KEYS
    for key, vec in maps_of(res).items():
        want = s.masker.inverse_transform(vec)
        np.testing.assert_array_equal(data_of(out[key]), data_of(want), err_msg=key)
        np.testing.assert_array_equal(out[key].affine, s.affine)
        vol = data_of(out[key])
        assert vol.shape == SHAPE and np.all(vol[~s.mask] == 0)
        np.testing.assert_array_equal(vol[s.mask], vec)
        # Masked again, an image is the map.
        np.testing.assert_array_equal(s.masker.transform(out[key]), vec)
    # No permutation p is 0, so those p-maps are finite, and p = 1 reads as 0.
    assert res.fwe.p_fwe.max() == 1.0 and res.tfce.p_fwe.max() == 1.0
    for key in ("logp_max_t", "logp_max_tfce"):
        vol = data_of(out[key])
        assert np.all(np.isfinite(vol)) and vol.min() == 0 and vol.max() <= np.log10(res.n_perm)
    # The images come back through Volume as they went out.
    back = ns.Volume([out["t"], out["tfce"]], s.masker)
    np.testing.assert_array_equal(back.y, np.stack([res.stat, res.tfce.map]))
    # Without TFCE there are three maps.
    off = run(s.imgs, s.masker, x=s.x, tfce=False)
    assert tuple(off.to_nilearn()) == KEYS[:3]


def test_to_nilearn_through_a_mask_image(scene, tmp_path):
    s = scene
    res = run(s.imgs, s.mask_img, x=s.x)
    assert res.origin is s.mask_img
    out = res.to_nilearn()
    through_masker = res.to_nilearn(target=s.masker)
    assert tuple(out) == KEYS
    for key in KEYS:
        assert type(out[key]) is nib.Nifti1Image
        np.testing.assert_array_equal(data_of(out[key]), data_of(through_masker[key]), err_msg=key)
        np.testing.assert_array_equal(out[key].affine, s.affine)
        # The header is the mask's, with one change: the maps are float64, so
        # a file holds them as they are and not rounded to the mask's uint8.
        assert out[key].get_data_dtype() == np.float64
        out[key].to_filename(tmp_path / f"{key}.nii.gz")
        np.testing.assert_array_equal(nib.load(tmp_path / f"{key}.nii.gz").get_fdata(),
                                      data_of(out[key]), err_msg=key)
    assert s.mask_img.get_data_dtype() == np.uint8
    # A mask read from a file works the same.
    s.mask_img.to_filename(tmp_path / "mask.nii.gz")
    from_file = res.to_nilearn(target=nib.load(tmp_path / "mask.nii.gz"))
    np.testing.assert_array_equal(data_of(from_file["tfce"]), data_of(out["tfce"]))


def test_target_is_needed_without_an_origin_and_replaces_one(scene, tmp_path):
    s = scene
    dom = ns.Domain.from_mask(s.mask)
    plain = run(s.y, dom, x=s.x)
    with_origin = run(s.imgs, s.masker, x=s.x)
    assert_same(plain, with_origin)
    with_origin.save(tmp_path / "result.npz")
    loaded = ns.Results.load(tmp_path / "result.npz")
    want = with_origin.to_nilearn()
    for res in (plain, loaded):
        assert res.origin is None
        with pytest.raises(ValueError, match="pass target"):
            res.to_nilearn()
        for target in (s.masker, s.mask_img):
            out = res.to_nilearn(target=target)
            for key in KEYS:
                np.testing.assert_array_equal(data_of(out[key]), data_of(want[key]), err_msg=key)
    # A target replaces the origin: the same voxels on another grid.
    moved = s.affine.copy()
    moved[:3, 3] += 10.0
    for target in (nib.Nifti1Image(s.mask.astype(np.uint8), moved),
                   NiftiMasker(mask_img=nib.Nifti1Image(s.mask.astype(np.uint8), moved)).fit()):
        out = with_origin.to_nilearn(target=target)
        np.testing.assert_array_equal(out["t"].affine, moved)
        np.testing.assert_array_equal(data_of(out["t"]), data_of(want["t"]))


def test_to_nilearn_refusals(scene):
    s = scene
    res = run(s.imgs, s.masker, x=s.x)
    for target, match in [
        (ns.Domain.from_mask(s.mask), "target must be a fitted masker or a mask image, got Domain"),
        (s.mask, "target must be a fitted masker or a mask image, got ndarray"),
        ("mask.nii.gz", "target must be a fitted masker or a mask image, got str"),
        (NiftiMasker(mask_img=s.mask_img), "not fitted"),
        (surface_masker(), "mask_img_ is not an image"),
    ]:
        with pytest.raises(ValueError, match=match):
            res.to_nilearn(target=target)


def test_to_nilearn_refuses_wrong_node_count(scene):
    s = scene
    res = run(s.imgs, s.masker, x=s.x)
    # A mask with another number of voxels, as an image and inside a masker.
    smaller = s.mask.copy()
    smaller[tuple(np.argwhere(s.mask)[0])] = False
    smaller_img = nib.Nifti1Image(smaller.astype(np.uint8), s.affine)
    v = int(s.mask.sum())
    for target in (smaller_img, NiftiMasker(mask_img=smaller_img).fit()):
        with pytest.raises(ValueError, match=f"the result has {v} nodes, the mask of target has {v - 1} voxels"):
            res.to_nilearn(target=target)
