"""The app without a browser: the process that runs the parts, the API of the
server, and what the popups ask."""

import http.client
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np
import pytest

import neurostats as ns
from neurostats import _popups
from neurostats._runner import Busy, Runner

nib = pytest.importorskip("nibabel")

IMPORTS = "import numpy as np\nimport neurostats as ns"
SHAPE = (12, 12, 12)
MINE = f"""
rng = np.random.default_rng(4)
m = np.ones({SHAPE}, bool)
y = rng.standard_normal((24, m.sum()))
x = rng.standard_normal(24)
y[:, :60] += 2 * x[:, None]
"""
BRAIN = "brain = ns.Volume(y, ns.Domain.from_mask(m))"
BEHAVIOR = "behavior = ns.Behavior(x)"
CHECK = "ns.check_data(brain, behavior)"
FWE = "res = brain.glm(behavior).fwe(n_perm=50)"
IMAGES = _popups.Images()
LONG = "res = brain.glm(behavior).tfce(n_perm=1000000)"


@pytest.mark.parametrize("scores", [1, 2, "bca"])
def test_stop_interrupts_the_draws(scores):
    code = f"""
import _thread, threading, time
import nibabel as nib, numpy as np, neurostats as ns
rng = np.random.default_rng(0)
m = np.ones((20, 25, 40), bool)
vol = ns.Volume(rng.standard_normal((40, m.sum())), ns.Domain.from_mask(m))
beh = ns.Behavior(rng.standard_normal({(40, 2) if scores == 2 else 40}))
def stop():
    time.sleep({4 if scores == "bca" else 0.5})
    global at
    at = time.monotonic()
    _thread.interrupt_main()
if {scores!r} == "bca":
    run = lambda: vol.bca(beh, n_perm=100000)
else:
    fit = vol.glm(beh)
    run = lambda: fit.tfce(n_perm=100000)
threading.Thread(target=stop).start()
try:
    run()
except KeyboardInterrupt:
    print("stopped after", time.monotonic() - at)
"""
    if scores == "bca":
        # Centres take time before the draws begin; a small brain keeps that short.
        code = code.replace("(20, 25, 40)", "(10, 10, 10)").replace("n_perm=100000", "n_perm=10**7")
        # BCA needs the size of a voxel.
        code = code.replace("ns.Domain.from_mask(m)", "nib.Nifti1Image(m.astype(np.uint8), np.diag([2, 2, 2, 1]))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.stdout.startswith("stopped after"), r.stdout + r.stderr
    assert float(r.stdout.split()[-1]) < 2


# --- the runner ---------------------------------------------------------------


@pytest.fixture
def runner(tmp_path):
    r = Runner(tmp_path)
    yield r
    r.close()


def run(r, part, code):
    """Runs a part and returns its state."""
    return r.run(part, code, IMPORTS)["parts"][part]


def ran(r):
    return [p["ran"] is not None for p in r.parts]


@pytest.fixture
def loaded(runner):
    for part, code in enumerate([MINE, BRAIN, BEHAVIOR, CHECK, FWE]):
        assert run(runner, part, code)["failed"] is None
    return runner


def test_facts_and_output(loaded):
    assert loaded.parts[1]["facts"] == "Volume(n=24, n_nodes=1728, origin=NoneType)"
    assert loaded.parts[3]["output"].startswith("rows paired by position")
    assert "FWE" in loaded.parts[4]["facts"]


def test_brain_run_clears_3_4_5_not_2(loaded):
    run(loaded, 5, "1")
    run(loaded, 1, BRAIN)
    assert ran(loaded) == [True, True, True, False, False, False]
    assert "NameError" in run(loaded, 5, "res")["failed"]


def test_analysis_run_clears_5(loaded):
    run(loaded, 5, "1")
    run(loaded, 4, FWE)
    assert ran(loaded) == [True, True, True, True, True, False]


def test_clear(loaded):
    loaded.clear(2)
    assert ran(loaded) == [True, True, False, False, False, False]
    assert "NameError" in run(loaded, 3, "behavior")["failed"]


def test_changed_my_code_makes_later_parts_stale_and_clears_nothing(loaded):
    run(loaded, 0, MINE)
    assert not any(p["stale"] for p in loaded.parts)
    run(loaded, 0, MINE + "z = 1\n")
    assert [p["stale"] for p in loaded.parts] == [False, True, True, True, True, False]
    assert ran(loaded) == [True] * 5 + [False]


@pytest.mark.parametrize("code, error", [
    ("brain = 3", "`brain` must be a Volume, the code made a int"),
    ("x = 3", "the code did not make `brain`"),
    ("raise OSError('no disk')", "OSError: no disk"),
])
def test_failed_load_leaves_no_brain(loaded, code, error):
    state = run(loaded, 1, code)
    assert error in state["failed"] and state["ran"] is None
    assert "_runner.py" not in state["failed"]
    assert "NameError: name 'brain' is not defined" in run(loaded, 4, FWE)["failed"]


def test_syntax_error_keeps_everything(loaded):
    state = run(loaded, 1, "brain = (")
    assert "SyntaxError" in state["failed"] and state["ran"] == BRAIN and state["tried"] == "brain = ("
    assert "_runner.py" not in state["failed"] and "ast.py" not in state["failed"]
    assert ran(loaded) == [True] * 5 + [False]
    assert run(loaded, 3, CHECK)["failed"] is None


def test_check_with_an_error_fails(loaded):
    run(loaded, 2, "behavior = ns.Behavior(x, ids=[str(i) for i in range(24)])")
    state = run(loaded, 3, CHECK)
    assert state["ran"] is None and state["failed"] and "Traceback" not in state["failed"]
    assert "error: " in state["output"]


def test_failed_analysis_keeps_res(loaded):
    before = loaded.parts[4]["facts"]
    state = run(loaded, 4, "res = brain.glm(behavior).fwe(n_perm=-1)")
    assert state["failed"] and state["ran"] == FWE and state["facts"] == before
    assert run(loaded, 5, "print(res)")["output"].strip() == before.strip()


def test_traceback_shows_the_line(loaded):
    failed = run(loaded, 0, "def f():\n    return 1 / 0\n\nf()")["failed"]
    assert 'File "<My code>", line 2, in f\n    return 1 / 0' in failed


def in_thread(r, part, code):
    """Starts a run and returns once the child is in it."""
    t = threading.Thread(target=r.run, args=(part, code, IMPORTS))
    t.start()
    while r.running is None:
        time.sleep(0.01)
    time.sleep(1)
    return t


def test_stop_keeps_brain_and_old_res(loaded):
    before = loaded.parts[4]["facts"]
    t = in_thread(loaded, 4, LONG)
    with pytest.raises(Busy):
        loaded.clear(1)
    loaded.stop()
    t.join(5)
    state = loaded.parts[4]
    assert not t.is_alive() and state["failed"] == "Stopped"
    assert state["ran"] == FWE and state["facts"] == before
    # A stop while nothing runs is ignored.
    loaded.stop()
    assert run(loaded, 5, "print(res)")["output"].strip() == before.strip()


def test_a_dead_child_is_reported_and_replaced(loaded):
    state = run(loaded, 5, "import os; os._exit(7)")
    assert "exit code 7" in state["failed"]
    assert ran(loaded) == [False] * 6
    assert run(loaded, 0, MINE)["failed"] is None


# --- the code of the popups ---------------------------------------------------


@pytest.mark.parametrize("part, settings", [
    (1, {"root": "/data/a b", "pattern": "**/sub-<id>_gm", "mean_above": 0.2}),
    (1, {"root": """it's "here"\\n""", "pattern": "<id>", "mask": "~/m'ask.nii"}),
    (2, {"path": "t.csv", "id": "id", "score": "the score", "confounds": ["age", 'se"x']}),
    (2, {"path": "t.csv", "id": "id", "score": "x", "confounds": []}),
    (4, {"method": "glm", "correction": "tfce", "n_perm": 5000, "seed": 2809}),
    (4, {"method": "glm", "correction": "fdr"}),
    (4, {"method": "mean_test", "n_perm": 100, "seed": 1}),
    (4, {"method": "bca", "radius_mm": 6.0, "n_perm": 100, "seed": 1}),
    (4, {"method": "bca", "n_perm": 100}),
    (4, {"method": "glm", "correction": "fwe"}),
    (4, {"method": "glm", "correction": "tfce", "mean_as_confound": True, "n_perm": 100}),
    (4, {"method": "glm", "correction": "fdr", "mean_as_confound": True}),
])
def test_settings_to_code_and_back(part, settings):
    assert _popups.parse(part, _popups.code_for(part, settings)) == settings


@pytest.mark.parametrize("part, code", [
    (1, "brain = load(x)"), (1, "brain = ("), (1, "x = 1\nbrain = ns.files.volume('a', '<id>', mean_above=0.2)"),
    (1, "brain = ns.files.volume('a', '<id>', mean_above=0.2, conn=6)"), (2, "behavior = ns.Behavior(x)"),
    (2, "behavior = ns.files.behavior('t.csv', id='id', score='x', confounds='age')"),
    (4, "res = brain.glm(behavior).tfce(n_perm=n)"), (4, "res = brain.glm(behavior).tfce(workers=2)"), (4, "res"),
])
def test_other_code_is_custom(part, code):
    assert _popups.parse(part, code) == {"custom": True}


def test_no_code_has_no_settings():
    assert _popups.parse(1, "\n") == {}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """Ten maps and a table of nine rows, eight of them with a map."""
    root = tmp_path_factory.mktemp("a study's data")
    rng = np.random.default_rng(5)
    x = rng.standard_normal(10)
    for k in range(10):
        data = (rng.standard_normal(SHAPE) + 3).astype(np.float32)
        data[2:6, 2:6, 2:6] += 2 * x[k]
        data[0] = 0
        (root / f"sub-{k:02d}").mkdir()
        nib.save(nib.Nifti1Image(data, np.diag([2.0, 2, 2, 1])), root / f"sub-{k:02d}" / "gm.nii.gz")
    rows = [f"{k:02d},{x[k] if k < 10 else 0},{20 + k}" for k in range(2, 11)]
    (root / "table.csv").write_text("id,score,age\n" + "\n".join(rows) + "\n")
    return root


def test_find(study):
    found = IMAGES.find(str(study), "sub-<id>/gm")
    assert (found["n"], found["ids"], found["first"], found["error"]) == (
        10, ["00", "01", "02", "03", "04"], "sub-00/gm.nii.gz", None)
    assert found["example"] == "sub-00/gm.nii.gz"
    assert "needs <id>" in IMAGES.find(str(study), "*/gm")["error"]
    assert "more than one image" in IMAGES.find(str(study), "s<id>b-*/gm")["error"]


def test_guess_from_the_file_list():
    def guess(paths):
        return _popups._guess(["notes.csv", "template/mni.nii.gz", *paths])

    aomic = [f"aomic250/maps/sub-{k:04d}_gm.nii.gz" for k in range(1, 30)]
    assert guess(aomic) == ("aomic250/maps/sub-<id>_gm.nii.gz", [])
    assert guess([f"sub-{k:02d}/ses-01/sub-{k:02d}_gm.nii" for k in range(12)]) == ("sub-<id>/ses-01/sub-<id>_gm.nii", [])
    for ids in (["0007", "0012", "0031"], ["abc", "dx", "kq"]):
        assert guess([f"data/{i}/map{i}.nii" for i in ids]) == ("data/<id>/map<id>.nii", [])
    assert guess([f"x/{i}.nii" for i in ("abc", "dx", "kq")]) == ("x/<id>.nii", [])
    # A run that changes with the id but does not hold it is any text.
    assert guess([f"s{k:02d}/scan_{2010 + k}.nii" for k in range(5)]) == ("s<id>/scan_*.nii", [])
    # Several maps per subject.
    maps = [f"data/wap{m}{i}.nii" for i in ("abc", "dx", "kq") for m in (1, 2)]
    assert guess(maps) == ("data/wap1<id>.nii", ["data/wap1<id>.nii", "data/wap2<id>.nii"])
    tissues = [f"{t}/sub-{k:02d}.nii" for t in ("gm", "wm") for k in range(8)]
    assert guess(tissues) == ("gm/sub-<id>.nii", ["gm/sub-<id>.nii", "wm/sub-<id>.nii"])
    # Ids of digits and letters are one part; two images still beat two strays.
    assert guess([f"S{i}/smwc1S{i}.nii" for i in ("01a", "02b", "03")]) == ("S<id>/smwc1S<id>.nii", [])
    assert guess(["sub-01.nii", "sub-02.nii", "group/mean.nii.gz"]) == ("sub-<id>.nii", [])
    assert guess([]) == ("**/<id>", [])
    assert guess(["only/one.nii"]) == ("**/<id>", [])


def test_rules_share_one_walk_and_a_new_folder_ends_the_last(study, monkeypatch):
    from neurostats import files

    images, walks, real = _popups.Images(), [], files._paths

    def paths(root, stop):
        walks.append(root)
        if root == "slow":
            # Another folder is asked for in the middle of this walk.
            images.find(str(study), "sub-<id>/gm")
            assert stop()
        return real(root, stop)

    monkeypatch.setattr(files, "_paths", paths)
    images.find("slow", "<id>")
    walks.clear()
    for pattern in ("<id>", "sub-<id>/gm"):
        images.find(str(study), pattern, again=True)
    assert walks == [str(study)]
    images.find(str(study), "<id>")
    assert len(walks) == 2


def test_summary():
    assert _popups._summary(["1.5", "NA", "", "3", "1.5"]) == {"number": True, "levels": 2, "about": "1.5 to 3 · 2 values · 2 missing"}
    assert _popups._summary(["M", "F", "", "M"]) == {"number": False, "levels": 2, "about": "M (2), F (1) · 1 missing"}
    assert _popups._summary(list("abcdeef")) == {"number": False, "levels": 6, "about": "6 values: e (2), a (1), b (1), c (1), d (1) …"}
    assert _popups._summary(["x", "x"])["levels"] == 1


def test_table(study):
    t = IMAGES.table(str(study / "table.csv"), str(study), "sub-<id>/gm")
    assert t["n"] == 9 and [c["name"] for c in t["columns"]] == ["id", "score", "age"]
    assert t["columns"][0]["images"] == 8
    assert t["columns"][2] == {"name": "age", "number": True, "levels": 9, "about": "22 to 30 · 9 values", "images": 0}
    assert IMAGES.table(str(study / "table.csv"), None, None)["columns"][0]["images"] is None


def test_listing(study):
    out = _popups.listing(str(study))
    assert out["files"] == ["table.csv"] and len(out["folders"]) == 10 and out["parent"] == str(study.parent)



def test_listing_opens_in_the_folder_of_the_app(study, monkeypatch):
    monkeypatch.chdir(study)
    assert _popups.listing(None)["path"] == str(study) and _popups.listing("sub-01")["path"] == str(study / "sub-01")


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root may enter every folder")
def test_listing_with_a_link_that_may_not_be_followed(tmp_path):
    (tmp_path / "closed" / "in").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "closed" / "in")
    (tmp_path / "closed").chmod(0)
    try:
        assert _popups.listing(str(tmp_path))["folders"] == ["closed"]
    finally:
        (tmp_path / "closed").chmod(0o700)


def popup_code(study):
    return {
        1: _popups.code_for(1, {"root": str(study), "pattern": "sub-<id>/gm", "mean_above": 0.5}),
        2: _popups.code_for(2, {"path": str(study / "table.csv"), "id": "id", "score": "score", "confounds": ["age"]}),
        4: _popups.code_for(4, {"method": "glm", "correction": "tfce", "n_perm": 200, "seed": 2809}),
    }


# --- the server ---------------------------------------------------------------


class App:
    """`python -m neurostats` and a client of it."""

    def __init__(self, folder, *args):
        for name in ("web", "viewer"):
            (folder / name).mkdir(exist_ok=True)
            (folder / name / "index.html").write_text(name)
        (folder / "secret.txt").write_text("secret")
        env = {**os.environ, "NEUROSTATS_WEB": str(folder / "web"), "NEUROSTATS_VIEWER": str(folder / "viewer"),
               "XDG_CACHE_HOME": str(folder / "cache")}
        self.proc = subprocess.Popen([sys.executable, "-m", "neurostats", "--no-browser", *args], env=env,
                                     stdout=subprocess.PIPE, text=True)
        self.link = self.proc.stdout.readline().strip()
        self.port, self.token = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/\?token=([\w-]+)", self.link).groups()

    def ask(self, method, path, body=None, **headers):
        """(status, body) of a request."""
        c = http.client.HTTPConnection("127.0.0.1", int(self.port), timeout=30)
        c.request(method, path, None if body is None else json.dumps(body), {"X-Token": self.token, **headers})
        r = c.getresponse()
        return r.status, r.read()

    def run(self, part, code):
        status, body = self.ask("POST", "/api/run", {"part": part, "code": code, "imports": IMPORTS})
        assert status == 200, body
        return json.loads(body)["parts"][part]

    def state(self):
        return json.loads(self.ask("GET", "/api/state")[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = App(tmp_path_factory.mktemp("app"))
    yield app
    app.proc.terminate()
    app.proc.wait()


def test_request_without_token_is_refused(server):
    before = server.state()["parts"][0]["ran"]
    for token in ("", "wrong", "é"):
        c = http.client.HTTPConnection("127.0.0.1", int(server.port), timeout=10)
        c.request("POST", "/api/run", json.dumps({"part": 0, "code": "1", "imports": ""}),
                  {"X-Token": token.encode()})
        assert c.getresponse().status == 403
    assert server.state()["parts"][0]["ran"] == before


def test_wrong_host_is_refused(server):
    for path in ("/", "/api/state"):
        assert server.ask("GET", path, Host=f"evil.example:{server.port}")[0] == 403
        assert server.ask("GET", path, Host="localhost:1")[0] == 200
        assert server.ask("GET", path, Host="localhost")[0] == 200


def test_body_is_not_read_before_the_token(server):
    # A body announced but never sent: reading it first would hang until the timeout.
    c = http.client.HTTPConnection("127.0.0.1", int(server.port), timeout=10)
    c.putrequest("POST", "/api/run")
    c.putheader("Content-Length", str(10**9))
    c.endheaders()
    assert c.getresponse().status == 403
    assert server.ask("POST", "/api/run", **{"Content-Length": "x"})[0] == 400


def test_files_of_the_page_and_the_viewer(server):
    assert server.ask("GET", "/?token=x") == (200, b"web")
    assert server.ask("GET", "/viewer/index.html?data=..") == (200, b"viewer")
    for path in ("/../secret.txt", "/viewer/../../secret.txt", "/%2e%2e/secret.txt", "/data/../secret.txt",
                 "/data/abc/view.json", "/api/nothing", "/api/script"):
        assert server.ask("GET", path)[0] == 404, path


def test_popup_code_runs_like_plain_python(server, study):
    code = popup_code(study)
    for part in (0, 1, 2, 4):
        assert server.run(part, code.get(part, ""))["failed"] is None
    vol = ns.files.volume(study, "sub-<id>/gm", mean_above=0.5)
    beh = ns.files.behavior(study / "table.csv", id="id", score="score", confounds=["age"])
    res = vol.glm(beh).tfce(n_perm=200, seed=2809)

    # A view goes into a folder of its own, which the server serves.
    view = server.run(5, "res.view(background=brain.background_map)")["view"]
    status, body = server.ask("GET", f"/data/{view}/view.json", **{"X-Token": ""})
    assert status == 200 and json.loads(body)["background"] == "background.nii.gz"

    status, body = server.ask("GET", "/api/results.zip")
    assert status == 200
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert sorted(z.namelist()) == ["fdr_q.nii.gz", "fwe_p_fwe.nii.gz", "result.npz", "stat.nii.gz",
                                        "summary.txt", "tfce_p_fwe.nii.gz"]
        assert z.read("summary.txt").decode().strip() == str(res).strip()
        saved = ns.Results.load(io.BytesIO(z.read("result.npz")))
    assert np.array_equal(saved.tfce.p_fwe, res.tfce.p_fwe) and np.array_equal(saved.stat, res.stat)

    # Another page sees the same state.
    assert [p["ran"] for p in server.state()["parts"]][:3] == ["", code[1], code[2]]

    # A mean test has no map to write.
    assert server.run(4, "res = brain.mean_test(behavior, n_perm=50)")["failed"] is None
    with zipfile.ZipFile(io.BytesIO(server.ask("GET", "/api/results.zip")[1])) as z:
        assert sorted(z.namelist()) == ["result.npz", "summary.txt"]


def test_second_run_while_running_is_409_and_stop_gets_through(server):
    t = threading.Thread(target=server.run, args=(0, "while True: pass"))
    t.start()
    while server.state()["running"] != 0:
        time.sleep(0.02)
    assert server.ask("POST", "/api/run", {"part": 0, "code": "1", "imports": ""})[0] == 409
    assert server.ask("GET", "/api/results.zip")[0] == 409
    time.sleep(0.5)
    assert server.ask("POST", "/api/stop", {})[0] == 200
    t.join(5)
    assert not t.is_alive() and server.state()["parts"][0]["failed"] == "Stopped"


def test_popup_routes(server, study):
    status, body = server.ask("POST", "/api/code", {"part": 4, "settings": {"method": "glm", "correction": "fdr"}})
    assert json.loads(body) == {"code": "res = brain.glm(behavior).fdr()"}
    assert json.loads(server.ask("POST", "/api/parse", {"part": 4, "code": "x"})[1]) == {"custom": True}
    assert json.loads(server.ask("POST", "/api/find", {"root": str(study), "pattern": "sub-<id>/gm"})[1])["n"] == 10
    status, body = server.ask("POST", "/api/table", {"path": str(study / "none.csv")})
    assert status == 400 and "none.csv" in json.loads(body)["error"]
    # An error of any kind is an answer: here settings that JSON cannot hold.
    status, body = server.ask("POST", "/api/parse", {"part": 4, "code": "res = brain.glm(behavior).fwe(n_perm=b'x')"})
    assert status == 400 and json.loads(body)["error"]
    # The type stays with the message: a bare `'part'` says nothing.
    status, body = server.ask("POST", "/api/code", {})
    assert status == 400 and json.loads(body)["error"].startswith("KeyError: ")


def test_ctrl_c_ends_the_app_and_its_child(tmp_path):
    import signal

    app = App(tmp_path)
    pid = int(app.run(0, "import os\nos.getpid()")["output"])
    app.proc.send_signal(signal.SIGINT)
    assert app.proc.wait(10) == 0
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
