"""The app on a server: the detached app and the program that finds it, what it
keeps on disk, and "Connect to server" over a local sshd."""

import contextlib
import getpass
import http.client
import json
import os
import shlex
import signal
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from test_app import IMPORTS, App

import neurostats as ns
from neurostats import _connect

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the server side needs a POSIX system")
pytest.importorskip("nibabel")

# A brain with an image behind it, which BCA and the viewer need.
MINE = """
import nibabel as nib
rng = np.random.default_rng(4)
m = np.ones((8, 8, 8), np.uint8)
y = rng.standard_normal((24, m.sum()))
x = rng.standard_normal(24)
y[:, :60] += 2 * x[:, None]
"""
BRAIN = "brain = ns.Volume(y, nib.Nifti1Image(m, np.diag([2., 2, 2, 1])))"
BEHAVIOR = "behavior = ns.Behavior(x)"
TFCE = "res = brain.glm(behavior).tfce(n_perm=50)"
BCA = "res = brain.bca(behavior, n_perm=50)"
VIEW = "res.view(background=brain.background_map)"


def wait(until, seconds=20):
    """The first true value of ``until()``."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := until():
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    # An ended child that its parent has not asked for yet.
    with contextlib.suppress(OSError):
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
    return False


class Server:
    """The cache folder of one user of a server, and the app that runs there."""

    def __init__(self, folder):
        self.env = {**os.environ, "XDG_CACHE_HOME": str(folder / "server-cache"),
                    "NEUROSTATS_WEB": str(folder / "web"), "NEUROSTATS_VIEWER": str(folder / "viewer")}
        for name in ("web", "viewer"):
            (folder / name).mkdir(exist_ok=True)
            (folder / name / "index.html").write_text(f"{name} of the server")
        # The path of a socket may have about 100 characters.
        self.links = Path(tempfile.mkdtemp(prefix="nst-", dir="/tmp"))
        self.remote = folder / "server-cache" / "neurostats" / "remote"
        self.n = 0

    def session(self):
        try:
            return json.loads((self.remote / "session.json").read_text())
        except FileNotFoundError:
            return None

    def attach(self, **env):
        """(process, link) of an `--attach`."""
        self.n += 1
        link = self.links / f"{self.n}.sock"
        return subprocess.Popen([sys.executable, "-m", "neurostats", "--attach", str(link)], text=True,
                                env={**self.env, **env}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE), link

    def start(self, **env):
        """Starts the app and lets go of it."""
        p, _ = self.attach(**env)
        token = said(p)
        p.stdin.close()
        p.wait(10)
        return token

    def ask(self, method, path, body=None, token=None, path_to=None):
        s = self.session()
        c = http.client.HTTPConnection("localhost", timeout=30)
        c.sock = socket.socket(socket.AF_UNIX)
        c.sock.connect(str(path_to or s["socket"]))
        c.request(method, path, None if body is None else json.dumps(body),
                  {"X-Token": s["token"] if token is None else token, "Host": "localhost:1"})
        r = c.getresponse()
        return r.status, r.read()

    def run(self, part, code):
        status, body = self.ask("POST", "/api/run", {"part": part, "code": code, "imports": IMPORTS})
        assert status == 200, body
        return json.loads(body)["parts"][part]

    def state(self):
        return json.loads(self.ask("GET", "/api/state")[1])

    def load(self, analysis=TFCE):
        for part, code in ((0, MINE), (1, BRAIN), (2, BEHAVIOR), (4, analysis)):
            assert self.run(part, code)["failed"] is None

    def child(self):
        """The process id of the Python that runs the parts."""
        return int(self.run(5, "import os; os.getpid()")["output"])

    def end(self):
        shutil.rmtree(self.links)
        if s := self.session():
            with contextlib.suppress(OSError):
                os.kill(s["pid"], signal.SIGKILL)
            shutil.rmtree(Path(s["socket"]).parent, ignore_errors=True)


def said(p):
    """The token an `--attach` prints."""
    for line in p.stdout:
        if "token=" in line:
            return line.strip().partition("token=")[2]
    raise AssertionError(p.stderr.read())


@pytest.fixture
def there(tmp_path):
    s = Server(tmp_path)
    yield s
    s.end()


# --- start, rejoin, stop ------------------------------------------------------


def test_attach_starts_then_rejoins(there):
    first, link = there.attach()
    token, pid = said(first), there.session()["pid"]
    assert link.is_symlink()
    assert there.ask("GET", "/api/state", token="", path_to=link)[0] == 403
    assert there.ask("GET", "/api/state", path_to=link)[0] == 200
    first.stdin.close()
    assert first.wait(10) == 0 and not link.is_symlink() and not gone(pid)

    second, _ = there.attach()
    assert (said(second), there.session()["pid"]) == (token, pid)
    second.stdin.close()
    second.wait(10)


def test_two_attaches_at_once_start_one_app(there):
    both = [there.attach()[0] for _ in range(2)]
    assert said(both[0]) == said(both[1])
    for p in both:
        p.stdin.close()
        p.wait(10)


def test_attach_ends_when_the_app_is_gone(there):
    p, link = there.attach()
    said(p)
    os.kill(there.session()["pid"], signal.SIGKILL)
    assert p.wait(15) == 0 and p.stdout.read() == "NEUROSTATS_STOPPED\n" and not link.is_symlink()


def test_files_are_private(there):
    there.start()
    there.load()
    there.ask("PUT", "/api/script", {"codes": [""] * 6, "imports": []})

    def mode(path):
        return stat.S_IMODE(os.stat(path).st_mode)

    assert mode(there.remote) == mode(Path(there.session()["socket"]).parent) == 0o700
    names = sorted(p.name for p in there.remote.iterdir())
    assert names == ["background.npy", "lock", "log.txt", "mask.nii.gz", "res.json", "res.npz", "script.json",
                     "session.json"]
    assert {mode(there.remote / n) for n in names} == {0o600}


def test_left_over_session_file_starts_a_new_app(there):
    token, old = there.start(), there.session()
    os.kill(old["pid"], signal.SIGKILL)
    wait(lambda: gone(old["pid"]))
    assert there.start() != token
    shutil.rmtree(Path(old["socket"]).parent)


def test_app_on_another_node_is_named(there):
    there.remote.mkdir(parents=True)
    f = there.remote / "session.json"
    f.write_text(json.dumps({"host": "node7", "socket": "/x", "token": "t", "pid": 1, "version": "0"}))
    p, _ = there.attach()
    assert p.wait(10) == 1 and p.stdout.read() == "NEUROSTATS_NODE node7\n"
    # A file that is no longer renewed belongs to an app that is gone.
    os.utime(f, (time.time() - 400,) * 2)
    there.start()
    assert there.session()["host"] == socket.gethostname()


def test_app_that_does_not_start_shows_its_log(there):
    p, _ = there.attach(NEUROSTATS_WEB="/nonexistent")
    assert p.wait(60) == 1
    assert "the web page is missing from /nonexistent" in p.stderr.read()


@pytest.mark.parametrize("kills, linger, scope, warns", [
    (None, None, False, False), ("b false", "no", False, False), ("b true", "yes", True, False),
    ("b true", "no", False, True),
])
def test_start_command(tmp_path, monkeypatch, kills, linger, scope, warns):
    from neurostats._remote import start_command

    for name, says in (("busctl", kills), ("loginctl", f"Linger={linger}")):
        if kills is not None:
            (tmp_path / name).write_text(f"#!/bin/sh\necho '{says}'\n")
            (tmp_path / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    if kills is not None:
        os.symlink(shutil.which("sh", path="/bin:/usr/bin"), tmp_path / "sh")
    cmd, warning = start_command(["app"])
    assert cmd[-1] == "app" and (cmd[0] == "systemd-run") == scope and (warning is not None) == warns


def stopped(there, session, child=None):
    """Whether nothing is left of an app."""
    return (gone(session["pid"]) and (child is None or gone(child)) and there.session() is None
            and not Path(session["socket"]).parent.exists())


def test_idle_app_stops_and_cleans_up(there):
    there.start(NEUROSTATS_IDLE_SECONDS="1.5")
    session, child = there.session(), there.child()
    wait(lambda: stopped(there, session, child), 8)


def test_contact_keeps_the_app_and_a_request_without_token_does_not(there):
    there.start(NEUROSTATS_IDLE_SECONDS="2")
    session = there.session()
    for _ in range(6):
        time.sleep(1)
        assert there.ask("GET", "/api/state")[0] == 200
    with contextlib.suppress(OSError, TypeError):
        for _ in range(12):
            time.sleep(0.5)
            there.ask("GET", "/api/state", token="wrong")
    wait(lambda: stopped(there, session), 1)


def test_run_longer_than_the_idle_time_finishes(there):
    there.start(NEUROSTATS_IDLE_SECONDS="1.5")
    session = there.session()
    assert there.run(0, "import time\ntime.sleep(4)\nprint('done')")["output"] == "done\n"
    end = time.monotonic()
    assert not gone(session["pid"])
    wait(lambda: stopped(there, session), 8)
    assert time.monotonic() - end > 1.4


def test_run_finishes_when_the_client_goes_away(there):
    there.start()
    s = socket.socket(socket.AF_UNIX)
    s.connect(there.session()["socket"])
    body = json.dumps({"part": 0, "code": "import time\ntime.sleep(1)\nprint('done')", "imports": ""})
    s.sendall(f"POST /api/run HTTP/1.1\r\nHost: localhost:1\r\nX-Token: {there.session()['token']}\r\n"
              f"Content-Length: {len(body)}\r\n\r\n{body}".encode())
    wait(lambda: there.state()["running"] == 0)
    s.close()
    wait(lambda: there.state()["running"] is None)
    assert there.state()["parts"][0]["output"] == "done\n"


def test_quit_stops_a_run_and_leaves_no_process(there):
    there.start()
    session, child = there.session(), there.child()

    def run():
        with contextlib.suppress(OSError, http.client.HTTPException, AssertionError, TypeError):
            there.run(0, "while True: pass")

    threading.Thread(target=run).start()
    wait(lambda: there.state()["running"] == 0)
    assert there.ask("POST", "/api/quit", {})[0] == 200
    wait(lambda: stopped(there, session, child))


# --- what it keeps ------------------------------------------------------------


def test_damaged_script_is_put_aside(there):
    there.start()
    kept, broken = there.remote / "script.json", there.remote / "script.broken.json"
    for text in (b"", b"{", b"\xff", b"null", b"[]", b"{}", b'{"codes": 1, "imports": []}',
                 b'{"codes": [1], "imports": []}', b'{"codes": [], "imports": [null]}',
                 json.dumps({"codes": [""] * 7, "imports": []}).encode()):
        kept.write_bytes(text)
        assert there.ask("GET", "/api/script") == (200, b"{}"), text
        assert broken.read_bytes() == text and not kept.exists()
    script = {"codes": ["x = 1"] + [""] * 5, "imports": ["scipy"]}
    assert there.ask("PUT", "/api/script", script)[0] == 200
    assert json.loads(there.ask("GET", "/api/script")[1]) == script


@pytest.mark.parametrize("code, kind", [(TFCE, ns.Results), (BCA, ns.BcaResult)])
def test_new_app_brings_back_script_and_res(there, code, kind):
    there.start()
    there.load(code)
    script = {"codes": [MINE, BRAIN, BEHAVIOR, "", code, VIEW], "imports": ["scipy"]}
    assert there.ask("PUT", "/api/script", script)[0] == 200
    there.run(5, VIEW)
    files = sorted(m["file"] for m in json.loads(there.ask("GET", "/api/view/view.json")[1])["maps"])
    maps = [there.ask("GET", f"/api/view/{f}")[1] for f in (*files, "background.nii.gz")]
    facts, session = there.state()["parts"][4]["facts"], there.session()
    there.ask("POST", "/api/quit", {})
    wait(lambda: stopped(there, session))

    there.start()
    assert json.loads(there.ask("GET", "/api/script")[1]) == script
    parts = there.state()["parts"]
    assert [p["ran"] for p in parts] == [None, None, None, None, code, None]
    assert parts[4]["restored"] and parts[4]["facts"] == facts
    state = there.run(5, VIEW)
    assert state["failed"] is None and not any(p["ran"] for p in there.state()["parts"][:4])
    import gzip

    again = [there.ask("GET", f"/api/view/{f}")[1] for f in (*files, "background.nii.gz")]
    assert [gzip.decompress(a) for a in again] == [gzip.decompress(m) for m in maps]
    status, body = there.ask("GET", "/api/results.zip")
    assert status == 200
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(body)) as z:
        res = kind.load(io.BytesIO(z.read("result.npz")))
    kept = kind.load(there.remote / "res.npz")
    p = (lambda r: r.local.p_fwe) if kind is ns.BcaResult else (lambda r: r.tfce.p_fwe)
    assert np.array_equal(p(res), p(kept))


def test_running_brain_data_drops_the_kept_res(there):
    there.start()
    there.load()
    assert (there.remote / "res.json").exists()
    there.run(1, BRAIN)
    assert not (there.remote / "res.json").exists()


def test_a_kept_res_that_does_not_load_is_reported(there):
    there.start()
    there.load()
    session = there.session()
    there.ask("POST", "/api/quit", {})
    wait(lambda: stopped(there, session))
    (there.remote / "res.npz").write_bytes(b"old")
    there.start()
    state = there.state()["parts"][4]
    assert state["ran"] is None and "could not be read" in state["output"]


@pytest.mark.parametrize("local, server, ok", [
    ("0.4.0", "0.4.0", True), ("0.4.0", "0.4.3", True), ("0.4.2", "0.4.1", False),
    ("0.4.0", "0.3.1", False), ("0.4.0", "0.5.0", False), ("0.4.0", "1.4.0", False),
    ("0.4.0", "0.4.0.dev1", True), ("0.4.0", "garbage", False),
])
def test_version_rule(local, server, ok):
    assert _connect.compatible(local, server) is ok



def test_check_is_one_line():
    """csh and tcsh, login shells on some clusters, refuse a newline inside quotes."""
    assert "\n" not in _connect._CHECK
    assert "\\\\" not in _connect._CHECK  # fish reads a double backslash as one
    out = subprocess.run([sys.executable, "-c", _connect._CHECK], capture_output=True, text=True, check=True).stdout
    assert out.startswith("NEUROSTATS_CHECK ") and set(json.loads(out.split(" ", 1)[1])) == {"python", "os", "neurostats"}


def test_local_install_line_on_windows(monkeypatch):
    """cmd.exe reads double quotes, not single ones."""
    monkeypatch.setattr(_connect.sys, "executable", r"C:\Program Files\Python\python.exe")
    monkeypatch.setattr(_connect, "_WINDOWS", True)
    s = _connect._check({"python": "3.12.1", "os": "linux", "neurostats": "99.0.0"}, "lab", "python3")
    assert s["install"] == r'"C:\Program Files\Python\python.exe" -m pip install -U "neurostats~=99.0.0"'


# --- over ssh -----------------------------------------------------------------

needs_sshd = pytest.mark.skipif(not os.path.exists("/usr/sbin/sshd"), reason="no sshd")


class Here:
    """The app on the user's computer, with an ssh that reads only the files of
    the test, and the sshd it talks to."""

    def __init__(self, folder, there):
        self.folder, self.there = folder, there
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        for name in ("host", "user"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", folder / name], check=True)
        self.keys = folder / "authorized_keys"
        shutil.copy(folder / "user.pub", self.keys)
        env = " ".join(f'"{k}={there.env[k]}"' for k in ("XDG_CACHE_HOME", "NEUROSTATS_WEB", "NEUROSTATS_VIEWER"))
        (folder / "sshd_config").write_text(
            f"Port {port}\nListenAddress 127.0.0.1\nHostKey {folder}/host\nAuthorizedKeysFile {self.keys}\n"
            f"StrictModes no\nUsePAM no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n"
            f"PidFile none\nSetEnv {env}\n")
        self.sshd = subprocess.Popen(["/usr/sbin/sshd", "-D", "-e", "-f", folder / "sshd_config"],
                                     stderr=open(folder / "sshd.log", "w"))
        (folder / "known_hosts").write_text(f"[127.0.0.1]:{port} {(folder / 'host.pub').read_text()}")
        (folder / "ssh_config").write_text(
            f"Host *\nPort {port}\nIdentityFile {folder}/user\nIdentitiesOnly yes\nIdentityAgent none\n"
            f"UserKnownHostsFile {folder}/known_hosts\nGlobalKnownHostsFile none\n")
        ssh = folder / "ssh"
        ssh.write_text(f'#!/bin/sh\necho $$ >> {folder}/pids\nexec ssh -F {folder}/ssh_config "$@"\n')
        ssh.chmod(0o700)
        self.local = None
        self.port = port

    def start(self, ssh=None):
        before = os.environ.get("NEUROSTATS_SSH")
        os.environ["NEUROSTATS_SSH"] = str(ssh or self.folder / "ssh")
        (self.folder / "local").mkdir()
        try:
            self.local = App(self.folder / "local")
        finally:
            os.environ.pop("NEUROSTATS_SSH")
            if before is not None:
                os.environ["NEUROSTATS_SSH"] = before

    def pids(self):
        return [int(p) for p in (self.folder / "pids").read_text().split()]

    def state(self):
        return json.loads(self.local.ask("GET", "/api/connect")[1])

    def connect(self, python=sys.executable, user=None, **more):
        status, body = self.local.ask("POST", "/api/connect", {
            "host": "127.0.0.1", "user": getpass.getuser() if user is None else user, "python": str(python), **more})
        assert status == 200, body

    def until(self, *states, seconds=30):
        return wait(lambda: (s := self.state())["state"] in states and s, seconds)

    def prompt(self):
        return wait(lambda: self.state()["prompt"])

    def answer(self, text):
        assert self.local.ask("POST", "/api/answer", {"answer": text})[0] == 200

    def page(self, url):
        """The page at the forwarded address."""
        port, path = url.removeprefix("http://127.0.0.1:").split("/", 1)
        c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
        c.request("GET", "/" + path)
        return c.getresponse().read().decode()

    def end(self):
        if self.local:
            self.local.proc.send_signal(signal.SIGINT)
            self.local.proc.wait(15)
        self.sshd.terminate()
        self.sshd.wait()


@pytest.fixture
def here(tmp_path, there):
    h = Here(tmp_path, there)
    wait(lambda: "listening" in (tmp_path / "sshd.log").read_text())
    h.start()
    yield h
    h.end()


def links():
    return set(Path("/tmp").glob("neurostats-*.sock"))


@needs_sshd
def test_key_login_then_disconnect_then_rejoin(here):
    before = links()
    here.connect(save=True)
    s = here.until("connected", "failed")
    assert s["state"] == "connected", s
    assert s["version"] == ns.__version__ and s["saved"]["host"] == "127.0.0.1"
    assert here.page(s["url"]) == "web of the server"
    session, back = here.there.session(), s["url"].partition("back=")[2]
    assert here.local.token not in s["url"]

    from urllib.parse import unquote

    c = http.client.HTTPConnection("127.0.0.1", int(here.local.port), timeout=20)
    c.request("GET", "/disconnect?key=wrong")
    assert c.getresponse().status == 403
    c = http.client.HTTPConnection("127.0.0.1", int(here.local.port), timeout=20)
    c.request("GET", unquote(back).partition(here.local.port)[2])
    r = c.getresponse()
    assert r.status == 303 and r.headers["Location"] == here.local.link
    assert here.state()["state"] == "idle" and all(map(gone, here.pids()))
    wait(lambda: links() == before)
    assert not gone(session["pid"])

    here.connect()
    assert session["token"] in here.until("connected")["url"]
    assert here.state()["saved"] is None
    # The end of the local app is a disconnect too.
    here.local.proc.send_signal(signal.SIGINT)
    here.local.proc.wait(15)
    assert all(map(gone, here.pids())) and not gone(session["pid"])



@needs_sshd
def test_the_app_on_the_server_opens_in_the_folder_given(here):
    (here.folder / "study dir").mkdir()
    here.connect(folder=str(here.folder / "study dir"))
    assert here.until("connected", "failed")["warning"] is None
    assert here.there.session()["cwd"] == str(here.folder / "study dir")
    here.local.ask("POST", "/api/disconnect")
    here.connect(folder=str(here.folder))
    assert "already running in" in here.until("connected", "failed")["warning"]


@needs_sshd
def test_an_older_app_on_the_server_is_named(here):
    here.connect()
    assert here.until("connected", "failed")["warning"] is None
    here.local.ask("POST", "/api/disconnect")
    path = here.there.remote / "session.json"
    path.write_text(json.dumps({**here.there.session(), "version": "0.0.1"}))
    here.connect()
    assert "neurostats 0.0.1, not the installed" in here.until("connected", "failed")["warning"]


@needs_sshd
def test_key_with_passphrase_asks_in_the_page(here):
    subprocess.run(["ssh-keygen", "-q", "-p", "-P", "", "-N", "open sesame", "-f", here.folder / "user"], check=True)
    here.connect()
    assert "passphrase" in here.prompt()
    here.answer("open sesame")
    assert here.until("connected", "failed")["state"] == "connected"


@needs_sshd
def test_unknown_host_key_asks_and_cancel_ends(here):
    (here.folder / "known_hosts").write_text("")
    here.connect()
    assert "(yes/no" in here.prompt()
    here.local.ask("POST", "/api/answer", {"cancel": True})
    assert here.until("failed")["error"] == "Cancelled"
    here.connect()
    here.prompt()
    here.answer("yes")
    assert here.until("connected", "failed")["state"] == "connected"


@needs_sshd
def test_stop_app_leaves_no_process(here):
    here.connect()
    here.until("connected")
    session, child = here.there.session(), here.there.child()
    here.there.ask("POST", "/api/quit", {})
    wait(lambda: stopped(here.there, session, child))
    # The app has stopped for good, so no new one is started.
    here.until("stopped")
    wait(lambda: all(map(gone, here.pids())))
    assert here.there.session() is None and len(here.pids()) == 1


@needs_sshd
def test_dropped_connection_during_a_run(here):
    here.connect()
    url = here.until("connected")["url"]
    there = here.there
    there.load()
    run = threading.Thread(target=there.run, args=(0, "import time\ntime.sleep(3)\nprint('done')"))
    run.start()
    wait(lambda: there.state()["running"] == 0)
    os.kill(here.pids()[-1], signal.SIGKILL)
    here.until("reconnecting")
    again = here.until("connected")
    assert again["url"] == url and here.page(url) == "web of the server"
    run.join()
    assert there.state()["parts"][0]["output"] == "done\n" and there.state()["parts"][4]["ran"] == TFCE


@needs_sshd
def test_denied_login_ends_the_reconnect(here):
    here.connect()
    here.until("connected")
    here.keys.write_text("")
    os.kill(here.pids()[-1], signal.SIGKILL)
    assert "Permission denied" in here.until("failed")["error"]


@needs_sshd
def test_no_neurostats_gives_the_install_line(here):
    """The real check, with a Python that has no site-packages."""
    bare = here.folder / "my python"
    bare.write_text(f'#!/bin/sh\nexec {sys.executable} -I -S "$@"\n')
    bare.chmod(0o700)
    here.connect(bare)
    s = here.until("failed", "connected")
    assert (s["state"], s["reason"]) == ("failed", "missing")
    assert s["install"] == f'{shlex.quote(str(bare))} -m pip install "neurostats~={ns.__version__}"'
    assert here.there.session() is None


REAL = {"python": "3.12.1", "os": "linux", "neurostats": ns.__version__}


def bump(version, i):
    parts = [int(x) for x in version.split(".")[:3]]
    parts[i] += 1
    return ".".join(map(str, parts))


def fake_python(folder, check):
    """A Python that answers the server check with ``check`` and runs the real one otherwise."""
    path = folder / "fake-python"
    line = "NEUROSTATS_CHECK " + json.dumps(check)
    path.write_text(f'#!/bin/sh\ncase "$2" in *NEUROSTATS_CHECK*) echo {shlex.quote(line)}; exit 0;; esac\n'
                    f'exec {sys.executable} "$@"\n')
    path.chmod(0o700)
    return path


@needs_sshd
@pytest.mark.parametrize("change, reason", [
    ({"python": "2.7.18"}, "old_python"),
    ({"python": "3.10.4"}, "old_python"),
    ({"os": "win32"}, "unsupported_os"),
])
def test_server_check(here, change, reason):
    here.connect(fake_python(here.folder, {**REAL, **change}))
    s = here.until("failed", "connected")
    assert (s["state"], s["reason"]) == ("failed", reason)
    assert here.there.session() is None


@needs_sshd
@pytest.mark.parametrize("server, reason, install, where", [
    (None, "missing", f'-m pip install "neurostats~={ns.__version__}"', "ssh "),
    ("0.3.1", "outdated", f'-m pip install -U "neurostats~={ns.__version__}"', "ssh "),
    (bump(ns.__version__, 1), "outdated_local", f'-m pip install -U "neurostats~={bump(ns.__version__, 1)}"', "this computer"),
])
def test_install_lines(here, server, reason, install, where):
    fake = fake_python(here.folder, {**REAL, "neurostats": server})
    here.connect(fake)
    s = here.until("failed", "connected")
    assert (s["state"], s["reason"]) == ("failed", reason)
    assert here.there.session() is None
    python = sys.executable if where == "this computer" else str(fake)
    assert s["install"] == f"{shlex.quote(python)} {install}"
    assert where in s["error"] and "127.0.0.1" in s["error"]


@needs_sshd
@pytest.mark.parametrize("make", ["absent", "not executable"])
def test_no_python(here, make):
    path = here.folder / "nope"
    if make == "not executable":
        path.write_text("not a program\n")
    here.connect(path)
    s = here.until("failed", "connected")
    assert (s["state"], s["reason"]) == ("failed", "no_python")
    assert str(path) in s["error"]


@needs_sshd
def test_python_in_the_home_folder(here):
    home = Path.home()
    here.connect("~/" + os.path.relpath(sys.executable, home))
    assert here.until("connected", "failed", "missing")["state"] == "connected"


@needs_sshd
def test_a_host_cannot_be_an_option(here):
    for form in ({"host": "-oProxyCommand=touch x"}, {"host": ""}, {"host": "a", "user": "-l"}):
        assert here.local.ask("POST", "/api/connect", form)[0] == 400
    assert not (here.folder / "pids").exists()


PASSWORD_HOST = os.environ.get("NEUROSTATS_SSH_PASSWORD_HOST")


@pytest.mark.skipif(PASSWORD_HOST is None, reason="needs $NEUROSTATS_SSH_PASSWORD_HOST, user:password@port")
@pytest.mark.parametrize("right", [True, False])
def test_password_login(tmp_path, right):
    """Against an sshd that takes passwords, for the user and port given."""
    login, _, port = PASSWORD_HOST.rpartition("@")
    user, _, password = login.partition(":")
    ssh = tmp_path / "ssh"
    ssh.write_text(f'#!/bin/sh\nexec ssh -F none -p {port} -o PreferredAuthentications=password '
                   f'-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "$@"\n')
    ssh.chmod(0o700)
    here = Here.__new__(Here)
    here.folder = tmp_path
    here.start(ssh)
    try:
        here.connect(user=user)
        if right:
            assert "password" in here.prompt()
            here.answer(password)
            s = here.until("connected", "failed", seconds=60)
            assert s["state"] == "connected" and "<title>" in here.page(s["url"])
        else:
            for _ in range(3):
                here.prompt()
                here.answer("wrong")
                time.sleep(0.2)
            assert here.until("failed", seconds=60)["error"].startswith("The login failed.")
            assert here.local.run(0, "1 + 1")["output"] == "2\n"
    finally:
        here.local.proc.send_signal(signal.SIGINT)
        here.local.proc.wait(15)
