"""`neurostats.view`: a result as the folder the viewer reads, and `view()`,
which serves it; and where the viewer's files are."""

import json
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_bca import AFFINE, ellipsoid, scene

import neurostats as ns
from neurostats import _assets, view

nib = pytest.importorskip("nibabel")

MASK = ellipsoid()
IMG = nib.Nifti1Image(MASK.astype(np.uint8), AFFINE)


@pytest.fixture(scope="module")
def results():
    y, x, conf = scene(MASK)
    vol, beh = ns.Volume(y, IMG), ns.Behavior(x, confounds=conf)
    fit = vol.glm(beh)
    noise = ns.Behavior(np.random.default_rng(3).standard_normal(len(x)))
    return {"vol": vol, "fdr": fit.fdr(), "fwe": fit.fwe(n_perm=50), "tfce": fit.tfce(n_perm=50),
            "bca": vol.bca(beh, n_perm=100), "mean": vol.mean_test(beh, n_perm=50),
            "none": vol.bca(noise, n_perm=100)}


T, TFCE, FWE, FDR = ("t", "stat"), ("p FWE (TFCE)", "p"), ("p FWE", "p"), ("q FDR", "q")


@pytest.mark.parametrize("name, maps, by, summary, title", [
    ("fdr", [T, FDR], "q FDR", [], "glm · n = 30 · 2 confounds · FDR"),
    ("fwe", [T, FWE, FDR], "p FWE", ["p FWE"], "glm · n = 30 · 2 confounds · FWE, 50 draws"),
    ("tfce", [T, TFCE, FWE, FDR], "p FWE (TFCE)", ["p TFCE", "p FWE"],
     "glm · n = 30 · 2 confounds · TFCE, 50 draws"),
])
def test_description_of_results(results, name, maps, by, summary, title):
    d = view.describe(results[name])
    assert [(m["name"], m["kind"]) for m in d["maps"]] == maps
    assert d["default"] == {"map": "t", "mask_by": by, "below": 0.05}
    assert list(d["summary"]) == summary and d["title"] == title


def test_description_of_bca(results):
    d = view.describe(results["bca"])
    assert [(m["name"], m["kind"]) for m in d["maps"]] == [
        ("local z", "stat"), ("p FWE (local)", "p"), ("shared z", "stat")]
    assert "local" in results["bca"].found
    assert d["default"] == {"map": "local z", "mask_by": "p FWE (local)", "below": 0.05}
    assert list(d["summary"]) == ["p", "p shift", "p shared", "p local"]
    assert "local" not in results["none"].found
    assert view.describe(results["none"])["default"] == {"map": "shared z"}


@pytest.mark.parametrize("name", ["tfce", "bca"])
def test_files_hold_the_node_maps(results, name, tmp_path):
    res, vol = results[name], results["vol"]
    view.write(res, tmp_path, background=vol.background_map)
    saved = json.loads((tmp_path / "view.json").read_text())
    for m, want in zip(saved["maps"], view.describe(res)["maps"], strict=True):
        img = nib.load(tmp_path / m["file"])
        a = np.asarray(img.dataobj)
        assert a.dtype == np.float32 and np.array_equal(img.affine, AFFINE)
        assert np.array_equal(a[MASK], want["data"].astype(np.float32))
        assert (a[~MASK] == (0 if m["kind"] == "stat" else 1)).all()
    a = np.asarray(nib.load(tmp_path / saved["background"]["file"]).dataobj)
    assert np.array_equal(a[MASK], vol.background_map.astype(np.float32)) and not a[~MASK].any()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_background_map_is_the_mean_over_rows(dtype):
    y = scene(MASK)[0].astype(dtype)
    got = ns.Volume(y, IMG).background_map
    assert got.dtype == np.float64 and np.array_equal(got, y.astype(np.float64).mean(axis=0))


def test_what_write_refuses(results, tmp_path):
    with pytest.raises(ValueError, match="no map"):
        view.write(results["mean"], tmp_path)
    with pytest.raises(ValueError, match="per sphere centre"):
        view.write(results["bca"].local.centre_results, tmp_path)
    with pytest.raises(ValueError, match="one value per node"):
        view.write(results["fdr"], tmp_path, background=np.zeros(3))
    results["fdr"].save(tmp_path / "r.npz")
    loaded = ns.Results.load(tmp_path / "r.npz")
    with pytest.raises(ValueError, match="target"):
        view.write(loaded, tmp_path)
    view.write(loaded, tmp_path, target=IMG)
    assert (tmp_path / "stat.nii.gz").exists()


# --- serving ------------------------------------------------------------------


def get(url, **headers):
    """(status, body) of a GET."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def opened(results, tmp_path, monkeypatch):
    """The link `view()` opens, with a stand-in for the viewer's files."""
    (tmp_path / "viewer").mkdir()
    (tmp_path / "viewer" / "index.html").write_text("the viewer")
    (tmp_path / "secret.txt").write_text("secret")
    monkeypatch.setenv("NEUROSTATS_VIEWER", str(tmp_path / "viewer"))
    monkeypatch.setattr(view, "_interactive", lambda: True)
    links = []
    monkeypatch.setattr(_assets, "open_page", lambda url, handler: links.append(url))
    results["fwe"].view()
    return links[0]


def test_view_serves_the_viewer_and_the_result(opened):
    base, address = opened.split("?data=")
    data = address.removesuffix("view.json")
    assert data.endswith("/") and data != address
    assert get(opened) == (200, b"the viewer")
    status, body = get(base + address)
    assert status == 200 and json.loads(body)["default"]["mask_by"] == "p FWE"
    assert get(base + "data/view.json")[0] == 404
    assert get(base + "../secret.txt")[0] == get(base + data + "../../secret.txt")[0] == 404
    assert get(base + data)[0] == 404
    port = base.split(":")[2]
    assert get(opened, Host=f"evil.example:{port}")[0] == 403


def test_the_browser_gets_a_one_time_code(results, tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("the viewer")
    monkeypatch.setenv("NEUROSTATS_VIEWER", str(tmp_path))
    monkeypatch.setattr(view, "_interactive", lambda: True)
    opened = []
    monkeypatch.setattr(_assets.webbrowser, "open", opened.append)
    results["fwe"].view()
    [link] = opened
    assert "data-" not in link and "?once=" in link
    assert get(link) == (200, b"the viewer")
    assert get(link)[0] == 403


# --- the files -----------------------------------------------------------------


def test_missing_pages_name_the_build(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROSTATS_VIEWER", str(tmp_path))
    with pytest.raises(RuntimeError, match="npm run build"):
        _assets.files("viewer")
