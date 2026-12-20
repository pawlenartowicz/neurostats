"""Results in the browser: ``write`` puts a result into a folder as NIfTI maps
and one JSON description, the input of the viewer, and ``open_view`` serves
that folder with the viewer. nibabel is imported inside ``write``."""

from __future__ import annotations

import atexit
import json
import secrets
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import _arrays, _assets, _io
from .results.bca import BcaResult

_BELOW = 0.05
# In the app: called by `open_view` in place of opening a browser.
_in_app = None


def describe(res) -> dict:
    """The description of ``res`` the viewer reads (``view.json``), with the
    node map of each entry of ``maps`` under ``data``. A map of kind
    ``"stat"`` is signed, ``"p"`` and ``"q"`` hold plain values. ``p`` of a
    stat map names the p map that belongs to it, ``None`` for none; without
    ``p`` any p or q map of the result does."""
    if isinstance(res, BcaResult):
        maps = [
            {"name": "local z", "kind": "stat", "file": "local_z.nii.gz", "data": res.local.stat,
             "p": "p FWE (local)"},
            {"name": "p FWE (local)", "kind": "p", "file": "local_p_fwe.nii.gz", "data": res.local.p_fwe},
            {"name": "shared z", "kind": "stat", "file": "shared_z.nii.gz", "data": res.shared.stat,
             "p": None},
        ]
        default = {"map": "shared z"}
        if "local" in res.found:
            default = {"map": "local z", "mask_by": "p FWE (local)", "below": _BELOW}
        summary = {"p": res.p, **{f"p {k}": getattr(res, k).p for k in ("shift", "shared", "local")}}
        return {"title": _title("bca", res, f"{res.n_perm} draws"), "maps": maps, "default": default,
                "summary": summary}
    res._need_map()
    maps, summary, how = [], {}, "FDR"
    if res.fwe is not None:
        maps.append({"name": "p FWE", "kind": "p", "file": "fwe_p_fwe.nii.gz", "data": res.fwe.p_fwe})
        summary["p FWE"] = res.fwe.p
        how = f"FWE, {res.n_perm} draws"
    if res.tfce is not None:
        maps.insert(0, {"name": "p FWE (TFCE)", "kind": "p", "file": "tfce_p_fwe.nii.gz",
                        "data": res.tfce.p_fwe})
        summary = {"p TFCE": res.tfce.p, **summary}
        how = f"TFCE, {res.n_perm} draws"
    maps.append({"name": "q FDR", "kind": "q", "file": "fdr_q.nii.gz", "data": res.fdr.q})
    return {"title": _title(res.method, res, how),
            "maps": [{"name": "t", "kind": "stat", "file": "stat.nii.gz", "data": res.stat}, *maps],
            "default": {"map": "t", "mask_by": maps[0]["name"], "below": _BELOW},
            "summary": summary}


def _title(method: str, res, how: str) -> str:
    c = res.settings["c"]
    confounds = [] if c == 0 else [f"{c} confound{'s' if c > 1 else ''}"]
    return " · ".join([method, f"n = {len(res.rows)}", *confounds, how])


def write(res, folder, background=None, target=None) -> None:
    """Writes ``view.json`` and the maps it names into ``folder``, as float32
    NIfTI on the affine of the mask of ``target`` (or of the origin of
    ``res``). Outside the mask a p or q map is 1 and any other map 0.
    ``background``: one value per node, or ``None``."""
    view = describe(res)
    import nibabel as nib

    n_nodes = len(view["maps"][0]["data"])
    mask_img, domain = _io.target_mask(res.origin if target is None else target, n_nodes)
    folder = Path(folder)

    def save(name, data, fill):
        volume = _arrays.scatter(data, domain, fill).astype(np.float32)
        nib.save(nib.Nifti1Image(volume, mask_img.affine), folder / name)

    if background is not None:
        background = np.asarray(background)
        if background.shape != (n_nodes,):
            raise ValueError(f"background must have one value per node ({n_nodes},), got {background.shape}")
        save("background.nii.gz", background, 0.0)
        view["background"] = {"file": "background.nii.gz"}
    for m in view["maps"]:
        save(m["file"], m.pop("data"), 0.0 if m["kind"] == "stat" else 1.0)
    (folder / "view.json").write_text(json.dumps(view), encoding="utf-8")


def _interactive() -> bool:
    ipython = sys.modules.get("IPython")
    return hasattr(sys, "ps1") or (ipython is not None and ipython.get_ipython() is not None)


def open_view(res, background=None, target=None) -> None:
    """Opens ``res`` in the viewer; see ``Results.view``."""
    if _in_app is not None:
        return _in_app(res, background, target)
    tmp = tempfile.TemporaryDirectory(prefix="neurostats-")
    atexit.register(tmp.cleanup)
    write(res, tmp.name, background, target)
    viewer = _assets.files("viewer")
    # Another user of this computer can reach the port; the name of the data
    # folder is what they cannot guess.
    data = f"data-{secrets.token_hex(16)}"

    class Handler(_assets.Handler):
        def roots(self):
            return {"/": viewer, f"/{data}/": tmp.name}

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/?data={data}/view.json"
    print(url, flush=True)
    _assets.open_page(url, Handler)
    if _interactive():
        return
    print("Press Ctrl+C to close the viewer.", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
