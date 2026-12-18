"""`ns.files`: the file pattern, the maps of a folder as a `Volume`, and the
columns of a table as a `Behavior`."""

import numpy as np
import pytest

import neurostats as ns
from neurostats.files import _find

nib = pytest.importorskip("nibabel")

SHAPE = (6, 5, 4)
# x and z run from high to low world coordinates.
AFFINE = np.array([[-2.0, 0, 0, 5], [0, 2, 0, -4], [0, 0, -2, 3], [0, 0, 0, 1]])


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_double_star_matches_any_depth(tmp_path):
    for p in ["a/s01/x.nii", "a/b/s02/x.nii.gz", "a/b/c/s03/x.nii"]:
        touch(tmp_path / p)
    assert list(_find(tmp_path, "a/**/<id>/x")) == ["s03", "s02", "s01"]


def test_id_twice_must_agree(tmp_path):
    touch(tmp_path / "s01/wsub-s01_T1.nii")
    touch(tmp_path / "s02/wsub-s09_T1.nii")
    assert _find(tmp_path, "<id>/wsub-<id>_T1") == {"s01": "s01/wsub-s01_T1.nii"}


def test_two_files_for_one_id(tmp_path):
    touch(tmp_path / "s01/a.nii")
    touch(tmp_path / "s01/a.nii.gz")
    with pytest.raises(ValueError, match="s01"):
        _find(tmp_path, "<id>/a")


def test_no_match_and_no_id(tmp_path):
    with pytest.raises(ValueError, match="nothing/<id>"):
        _find(tmp_path, "nothing/<id>")
    with pytest.raises(ValueError, match="needs <id>"):
        _find(tmp_path, "*/x")


def test_regex_characters_are_literal(tmp_path):
    touch(tmp_path / "run(1)+s01.nii")
    touch(tmp_path / "run11s02.nii")
    assert list(_find(tmp_path, "run(1)+<id>")) == ["s01"]


@pytest.fixture
def study(tmp_path):
    """Eight float32 images `sub-<id>.nii.gz`, ids `000` to `007`."""
    imgs = np.random.default_rng(0).random((8, *SHAPE)).astype(np.float32)
    for i, v in enumerate(imgs):
        nib.save(nib.Nifti1Image(v, AFFINE), tmp_path / f"sub-{i:03}.nii.gz")
    return tmp_path, imgs


def mask_img(affine=AFFINE):
    mask = np.random.default_rng(1).random(SHAPE) < 0.6
    return nib.Nifti1Image(mask.astype(np.uint8), affine)


@pytest.mark.filterwarnings("ignore:boolean values for 'standardize':FutureWarning")
def test_node_order_equals_niftimasker(study):
    maskers = pytest.importorskip("nilearn.maskers")
    root, _ = study
    v = ns.files.volume(root, "sub-<id>", mask=mask_img())
    want = maskers.NiftiMasker(mask_img()).fit().transform(sorted(map(str, root.glob("*.nii.gz"))))
    assert v.y.dtype == np.float32 and np.array_equal(v.y, want)


def test_mean_above_equals_hand_mask(study):
    root, imgs = study
    v = ns.files.volume(root, "sub-<id>", mean_above=0.5)
    want = imgs.astype(np.float64).mean(0) > 0.5
    assert np.array_equal(v.domain.mask, want) and np.array_equal(v.y, imgs[:, want])
    assert v.ids == [f"{i:03}" for i in range(8)]


def test_mask_file_and_image_give_the_same_volume(study):
    root, _ = study
    nib.save(mask_img(), root / "mask.nii")
    a = ns.files.volume(root, "sub-<id>", mask=mask_img())
    b = ns.files.volume(root, "sub-<id>", mask=root / "mask.nii")
    assert np.array_equal(a.y, b.y) and np.array_equal(a.domain.mask, b.domain.mask)


def test_both_or_neither_raise(study):
    for kw in ({}, {"mask": mask_img(), "mean_above": 0.2}):
        with pytest.raises(ValueError, match="exactly one of mask and mean_above"):
            ns.files.volume(study[0], "sub-<id>", **kw)


@pytest.mark.parametrize("kw", [{"mean_above": -1.0}, {"mask": nib.Nifti1Image(np.ones(SHAPE), AFFINE)}])
def test_non_finite_voxels_are_left_out(study, kw):
    root, imgs = study
    imgs[2, 1, 1, 1] = np.nan
    nib.save(nib.Nifti1Image(imgs[2], AFFINE), root / "sub-002.nii.gz")
    with pytest.warns(UserWarning, match="^1 voxels"):
        v = ns.files.volume(root, "sub-<id>", **kw)
    assert v.n_nodes == np.prod(SHAPE) - 1 and not v.domain.mask[1, 1, 1]
    assert v.y.dtype == np.float32 and np.array_equal(v.y, imgs[:, v.domain.mask])


def test_other_grid_raises(study):
    root, imgs = study
    with pytest.raises(ValueError, match="mask is not on the grid"):
        ns.files.volume(root, "sub-<id>", mask=mask_img(np.eye(4)))
    nib.save(nib.Nifti1Image(imgs[5], np.eye(4)), root / "sub-005.nii.gz")
    with pytest.raises(ValueError, match="sub-005.nii.gz is not on the grid"):
        ns.files.volume(root, "sub-<id>", mean_above=0.5)


def test_4d_with_one_volume_is_3d(study):
    root, imgs = study
    nib.save(nib.Nifti1Image(imgs[0][..., None], AFFINE), root / "sub-000.nii.gz")
    assert np.array_equal(ns.files.volume(root, "sub-<id>", mean_above=-1).y[0], imgs[0].ravel())


def test_results_go_back_through_the_mask(study):
    v = ns.files.volume(study[0], "sub-<id>", mean_above=0.5)
    out = v.glm(ns.Behavior(np.arange(8.0), ids=v.ids)).fdr().to_nilearn()
    assert np.array_equal(out["t"].affine, AFFINE) and out["t"].shape == SHAPE


TABLE = "id,score,age,group\n007,1.5,30,b\n012,2.5,NA,a\n003,NaN,,\n001,0.5,50,b\n"


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text(TABLE)
    return path


def test_numbers_and_missing_cells(table):
    beh = ns.files.behavior(table, id="id", score="score", confounds=["age"])
    assert beh.ids == ["007", "012", "003", "001"] and beh.levels is None
    assert np.array_equal(beh.score, [1.5, 2.5, np.nan, 0.5], equal_nan=True)
    assert np.array_equal(beh.confounds, [[30], [np.nan], [np.nan], [50]], equal_nan=True)


def test_two_number_confounds_are_columns(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("id,x,y\na,1,2\nb,3,4\n")
    assert np.array_equal(ns.files.behavior(path, id="id", confounds=["x", "y"]).confounds, [[1, 2], [3, 4]])


def test_text_columns_are_coded(table):
    beh = ns.files.behavior(table, id="id", score="group")
    assert beh.levels == {"score": ("a", "b")}
    assert np.array_equal(beh.score, [1, 0, np.nan, 1], equal_nan=True)
    beh = ns.files.behavior(table, id="id", score="score", confounds=["age", "group"])
    assert beh.levels == {1: ("a", "b")}
    assert np.array_equal(beh.confounds[:, 1], [1, 0, np.nan, 1], equal_nan=True)


def test_empty_id_raises(table):
    table.write_text(TABLE.replace("003", ""))
    with pytest.raises(ValueError, match="ids must be strings or integers, got None"):
        ns.files.behavior(table, id="id", score="score")


def test_unknown_column_lists_the_columns(table):
    with pytest.raises(ValueError, match="no column 'iq'; the columns are id, score, age"):
        ns.files.behavior(table, id="id", score="iq")


def test_tsv_and_byte_order_mark(table):
    want = ns.files.behavior(table, id="id", score="score")
    tsv = table.with_suffix(".tsv")
    tsv.write_text("\ufeff" + TABLE.replace(",", "\t"), encoding="utf-8")
    got = ns.files.behavior(tsv, id="id", score="score")
    assert got.ids == want.ids and np.array_equal(got.score, want.score, equal_nan=True)


def test_row_of_another_length_raises(table):
    table.write_text(TABLE + "002,1\n")
    with pytest.raises(ValueError, match="row 6 .* has 2 cells, the header has 4"):
        ns.files.behavior(table, id="id", score="score")


def test_pairs_with_volume_by_id(study, table):
    v = ns.files.volume(study[0], "sub-<id>", mean_above=0.5)
    check = ns.check_data(v, ns.files.behavior(table, id="id", score="score"))
    assert check.no_brain == ["012"] and check.missing == ["003"]
    assert [v.ids[i] for i in check.rows] == ["001", "007"]
