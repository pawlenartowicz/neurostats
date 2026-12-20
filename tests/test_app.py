"""The app without a browser: the process that runs the parts, the API of the
server, and what the popups ask."""

import gzip
import http.client
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

import neurostats as ns
from neurostats import _app, _popups, _progress, view
from neurostats._api import Api, Refused
from neurostats._runner import Busy, ChildRunner, DirectRunner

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


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("scores", [1, 2, "bca"])
def test_stop_interrupts_the_draws(scores, n_jobs):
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
    run = lambda: vol.bca(beh, n_perm=100000, n_jobs={n_jobs})
else:
    fit = vol.glm(beh)
    run = lambda: fit.tfce(n_perm=100000, n_jobs={n_jobs})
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


ADVICE = "Take fewer subjects."


@pytest.fixture(params=["child", "direct"])
def runner(request, tmp_path, monkeypatch):
    if request.param == "child":
        r = ChildRunner(tmp_path, advice=ADVICE)
        yield r
        r.close()
    else:
        # A direct runner replaces both in this process; they come back after the test.
        monkeypatch.setattr(view, "_in_app", None)
        monkeypatch.setattr(_progress, "make", None)
        yield DirectRunner(tmp_path, lambda state: None, advice=ADVICE)


# What needs a process of its own: to die, and to be stopped from another thread.
in_a_child = pytest.mark.parametrize("runner", ["child"], indirect=True)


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


@in_a_child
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


@in_a_child
def test_a_dead_child_is_reported_and_replaced(loaded):
    state = run(loaded, 5, "import os; os._exit(7)")
    assert state["failed"] == f"Python stopped (exit code 7), and everything in memory is gone. {ADVICE}"
    assert ran(loaded) == [False] * 6
    assert run(loaded, 0, MINE)["failed"] is None


@pytest.mark.parametrize("code, advised", [
    ("np.empty(2**50)", "data type float64"),
    ("np.empty((2**50, 2**10))", "maximum possible size"),
    # As a panic of the Rust core arrives, which needs an allocation over the limit of a 32-bit build.
    ("class PanicException(BaseException): pass\nraise PanicException('capacity overflow')", "capacity overflow"),
    ("np.empty(-1)", None),
])
def test_too_little_memory_gives_the_advice(runner, code, advised):
    failed = run(runner, 0, code)["failed"]
    # One line holds both: a step of the page shows the last line only.
    last = failed.splitlines()[-1]
    assert failed.startswith("Traceback") and (ADVICE in failed) == (advised is not None)
    assert advised is None or last.endswith(f"{advised}. {ADVICE}")


def test_direct_runner_passes_on_every_state(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "_in_app", None)
    monkeypatch.setattr(_progress, "make", None)
    states = []
    r = DirectRunner(tmp_path, states.append, advice=ADVICE)
    run(r, 0, "from neurostats import _progress\nwith _progress.bar(4, 'b') as show: show(1)")
    assert [(s["running"], s["parts"][0]["progress"]) for s in states] == [(0, None), (0, 0.25), (None, None)]
    assert states[-1] == r.state()


def test_a_replaced_file_and_a_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "_in_app", None)
    monkeypatch.setattr(_progress, "make", None)
    r = DirectRunner(tmp_path, lambda state: None, advice=ADVICE,
                     hint=lambda exc: "Choose it." if isinstance(exc, OSError) else "")
    named, other = 'x = \'a "b"\'', "behavior = ns.Behavior(np.arange(9.0), ids=None)"
    written = BRAIN + '  # "a \\"b\\""'
    for part, code in enumerate([MINE + named, written, other]):
        assert run(r, part, code)["failed"] is None
    r.outdate('a "b"')
    assert [p["ran"] == code for p, code in zip(r.parts, [MINE + named, written, other])] == [False, False, True]
    assert run(r, 3, "brain.y.shape[0]")["output"] == "24\n"
    assert run(r, 0, MINE)["failed"] is None and run(r, 0, "1 / 0")["failed"].endswith("by zero")
    failed = run(r, 2, "open('c')")["failed"]
    assert failed.startswith("Traceback") and failed.endswith("directory: 'c'. Choose it.")
    assert r.outdate("b")["parts"][2]["failed"] == failed
    assert r.outdate("c")["parts"][2]["failed"] is None


# --- the requests of both apps -------------------------------------------------


def test_stop_at_the_edges_of_the_code_of_a_part(tmp_path, monkeypatch):
    """A ``KeyboardInterrupt`` that comes just before the code or just after
    it still ends in a state without a running part."""
    monkeypatch.setattr(view, "_in_app", None)
    monkeypatch.setattr(_progress, "make", None)
    states, at = [], None

    def stoppable(on):
        if on is at:
            raise KeyboardInterrupt

    r = DirectRunner(tmp_path, states.append, advice=ADVICE, stoppable=stoppable)
    for at in (True, False):
        r.run(0, "x = 1", "")
        assert r.whole and states[-1]["running"] is None and states[-1]["parts"][0]["failed"] == "Stopped"
    at = None
    assert r.run(0, "x = 1", "")["parts"][0]["failed"] is None


def test_direct_runner_knows_when_its_own_code_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "_in_app", None)
    monkeypatch.setattr(_progress, "make", None)
    r = DirectRunner(tmp_path, lambda state: None, advice=ADVICE)
    r.run(0, "1 / 0", "")
    with pytest.raises(RuntimeError):
        r.export()
    assert r.whole
    # As with the memory full: after the code of the part, and in the reply.
    for name in ("settle", "reply"):
        with monkeypatch.context() as m:
            m.setattr(r._work, name, None)
            with pytest.raises((RuntimeError, TypeError)):
                r.run(0, "x = 1", "")
            assert not r.whole


def test_requests(runner):
    api = Api(runner)
    body = {"part": 0, "code": "x = 1", "imports": IMPORTS}
    assert api.handle("POST", "run", body)["parts"][0]["ran"] == "x = 1"
    state = api.handle("GET", "state", {})
    assert state["running"] is None and state["version"] == ns.__version__ and state["cwd"] == os.getcwd()
    with pytest.raises(Refused) as e:
        api.handle("GET", "results.zip", {})
    assert (e.value.status, str(e.value)) == (400, "KeyError: 'res'")
    assert api.handle("POST", "clear", {"part": 0})["parts"][0]["ran"] is None
    # The routes of a server, and names that are not routes.
    for method, path in (("POST", "stop"), ("POST", "list"), ("GET", "run"), ("GET", ""), ("GET", "view")):
        with pytest.raises(Refused) as e:
            api.handle(method, path, {})
        assert e.value.status == 404


def test_view_gives_only_what_the_latest_view_names(runner, tmp_path):
    def refused(name):
        with pytest.raises(Refused) as e:
            api.handle("GET", f"view/{name}", {})
        return e.value.status == 404

    api = Api(runner)
    assert refused("view.json")
    brain = "import nibabel as nib\nbrain = ns.Volume(y, nib.Nifti1Image(m.astype(np.uint8), np.eye(4)))"
    for part, code in ((0, MINE), (1, brain), (2, BEHAVIOR), (4, FWE), (5, "res.view(background=y[0])")):
        assert run(runner, part, code)["failed"] is None
    (folder,) = tmp_path.glob("view-*")
    described = json.loads(api.handle("GET", "view/view.json", {}).read_text())
    names = [described["background"]["file"], *(m["file"] for m in described["maps"])]
    for name in names:
        assert api.handle("GET", f"view/{name}", {}) == folder / name and (folder / name).is_file()

    (tmp_path / "secret").write_text("secret")
    (folder / "other.nii.gz").write_text("not in view.json")
    (folder / "link").symlink_to(tmp_path / "secret")
    for name in ("", ".", "..", "../secret", "%2e%2e/secret", "..%2fsecret", "link", "other.nii.gz",
                 str(tmp_path / "secret"), f"../{folder.name}/stat.nii.gz", "./stat.nii.gz", "stat.nii.gz/",
                 "/stat.nii.gz"):
        assert refused(name), name

    # Not what the view wrote: names changed by user code, a file that is gone, a broken description.
    (folder / "folder").mkdir()
    changed = ["../secret", str(tmp_path / "secret"), "link", "folder", ".", "", "gone.nii.gz"]
    (folder / "view.json").write_text(json.dumps({"maps": [{"file": f} for f in changed]}))
    for name in changed:
        assert refused(name), name
    for text in ("[]", "{}", '{"maps": [{}]}', '{"maps": 1}', "null", "{",
                 '{"maps": [], "background": "stat.nii.gz"}'):
        (folder / "view.json").write_text(text)
        assert refused("stat.nii.gz") and refused("view.json"), text

    # A new view takes the place of this one; without a background it names none.
    run(runner, 5, "res.view()")
    assert api.handle("GET", "view/stat.nii.gz", {}).parent != folder and refused("background.nii.gz")
    runner.clear(5)
    assert refused("view.json") and refused("stat.nii.gz")


# --- the code of the popups ---------------------------------------------------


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
        1: f'brain = ns.files.volume(\n    "{study}",\n    "sub-<id>/gm",\n    mean_above=0.5,\n)',
        2: f'behavior = ns.files.behavior(\n    "{study / "table.csv"}",\n    id="id",\n    score="score",\n    confounds=["age"],\n)',
        4: "res = brain.glm(behavior).tfce(\n    n_perm=200,\n    seed=2809,\n)",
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


def test_file_deleted_before_it_is_sent_is_404(tmp_path):
    # A new view deletes the files of the last one, also between the answer of `handle` and the reading.
    class Handler(_app._Handler):
        app = SimpleNamespace(token="t", contact=0, handle=lambda *request: tmp_path / "stat.nii.gz")
        headers, rfile = {"X-Token": "t"}, io.BytesIO()

        def __init__(self):
            self.api("GET", "/api/view/stat.nii.gz")

        def answer(self, *sent):
            self.sent = sent

    assert Handler().sent == (404, "application/json", b'{"error": "not a file of the view"}')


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
    assert server.ask("GET", "/viewer/?data=..") == (200, b"viewer")
    for path in ("/../secret.txt", "/viewer/../../secret.txt", "/%2e%2e/secret.txt", "/data/../secret.txt",
                 "/data/abc/view.json", "/api/nothing", "/api/script"):
        assert server.ask("GET", path)[0] == 404, path


def test_json_has_its_type_on_every_system(monkeypatch):
    # Python 3.13 and newer ask the second one.
    for name in ("guess_type", "guess_file_type"):
        monkeypatch.setattr(mimetypes, name, lambda *a, **k: (None, None), raising=False)
    handler = _app._Handler.__new__(_app._Handler)
    assert handler.guess_type("view.json") == "application/json"


def test_popup_code_runs_like_plain_python(server, study):
    code = popup_code(study)
    for part in (0, 1, 2, 4):
        assert server.run(part, code.get(part, ""))["failed"] is None
    vol = ns.files.volume(study, "sub-<id>/gm", mean_above=0.5)
    beh = ns.files.behavior(study / "table.csv", id="id", score="score", confounds=["age"])
    res = vol.glm(beh).tfce(n_perm=200, seed=2809)

    # The maps of a view, only with the token.
    view = server.run(5, "res.view(background=brain.background_map)")["view"]
    status, body = server.ask("GET", "/api/view/view.json")
    assert status == 200 and json.loads(body)["background"] == {"file": "background.nii.gz"}
    status, body = server.ask("GET", "/api/view/stat.nii.gz")
    mask = np.asarray(vol.origin.dataobj).astype(bool)
    stat = np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(body)).dataobj)
    assert status == 200 and np.array_equal(stat[mask], res.stat.astype(np.float32))
    assert server.ask("GET", f"/data/{view}/view.json")[0] == 404
    assert server.ask("GET", "/api/view/view.json", **{"X-Token": ""})[0] == 403
    for name in ("", "../results.zip", "%2e%2e/results.zip", "..%2fresults.zip", "/etc/hostname", "%2fetc%2fhostname"):
        assert server.ask("GET", f"/api/view/{name}")[0] == 404, name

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
    assert json.loads(server.ask("POST", "/api/find", {"root": str(study), "pattern": "sub-<id>/gm"})[1])["n"] == 10
    status, body = server.ask("POST", "/api/table", {"path": str(study / "none.csv")})
    assert status == 400 and "none.csv" in json.loads(body)["error"]
    # An error of any kind is an answer; the type stays with the message: a bare `'root'` says nothing.
    status, body = server.ask("POST", "/api/find", {})
    assert status == 400 and json.loads(body)["error"].startswith("KeyError: ")


def test_ctrl_c_ends_the_app_and_its_child(tmp_path):
    import signal

    app = App(tmp_path)
    pid = int(app.run(0, "import os\nos.getpid()")["output"])
    app.proc.send_signal(signal.SIGINT)
    assert app.proc.wait(10) == 0
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
