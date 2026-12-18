"""The side of "Connect to server" that runs on the user's computer: one ssh
process that starts or finds the app on the server (`_remote.attach`) and
forwards a local port to it."""

from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlencode

# Seconds before each new try after a drop; the last one repeats.
_WAITS = (2, 5, 10, 30)


def _parts(version: str) -> tuple[int, int, int] | None:
    """The leading ``X.Y.Z`` of ``version``, or ``None``."""
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return None if m is None else tuple(int(x) for x in m.groups())


def compatible(local: str, server: str) -> bool:
    """Whether the app here can use the app of the server: the same major and
    minor version, and a patch on the server equal or higher. Changes within a
    minor version only add. A version without a leading ``X.Y.Z`` fits nothing."""
    a, b = _parts(local), _parts(server)
    return a is not None and b is not None and a[:2] == b[:2] and b[2] >= a[2]


# Runs first, with the Python given for the server. Any Python, 2.7 on, must
# get to the print, so: no f-strings, and no import that may be missing. Sent
# as one line through exec(): csh and tcsh refuse a newline inside quotes.
# chr(10), not a backslash escape: fish reads a double backslash inside
# single quotes as one, which would put a raw newline in the string.
_CHECK = "exec(%r)" % (
    "import json, sys\n"
    "try:\n"
    "    from importlib.metadata import version\n"
    "    v = version('neurostats')\n"
    "except Exception:\n"
    "    v = None\n"
    "sys.stdout.write('NEUROSTATS_CHECK ' + json.dumps({'python': '%d.%d.%d' % sys.version_info[:3], "
    "'os': sys.platform, 'neurostats': v}) + chr(10))\n"
    "sys.stdout.flush()\n"
)
_WINDOWS = os.name == "nt"


def _shown(python: str) -> str:
    """``python`` as it is typed in a shell; ``~/`` stays the home folder."""
    return "~/" + shlex.quote(python[2:]) if python.startswith("~/") else shlex.quote(python)


def _in_sh(path: str) -> str:
    """``path`` quoted for ``sh``; ``~/`` stays the home folder, which a quoted ~ would not."""
    return '"$HOME"/' + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


def _check(found: dict, name: str, python: str) -> dict | None:
    """The final state for what the server check ``found``, or ``None`` when
    the app can start. ``name`` is the server as typed, ``python`` the Python
    the check ran."""
    from . import __version__ as local

    def failed(reason, error, install=None):
        return {"state": "failed", "reason": reason, "error": error, "final": True,
                **({"install": install} if install else {})}

    if not (found["os"].startswith("linux") or found["os"] == "darwin"):
        return failed("unsupported_os", f"The server has to run Linux or macOS; {name} runs {found['os']}.")
    if tuple(int(x) for x in found["python"].split(".")[:2]) < (3, 11):
        return failed("old_python", f"{name} has Python {found['python']}; neurostats needs 3.11 or newer. "
                                    "Give the path of a newer Python on the server.")
    server = found["neurostats"]
    if server is None:
        return failed("missing", f"neurostats is not installed on {name}. "
                                 f"Install it on the server: log in with ssh {name} and run:",
                      f'{_shown(python)} -m pip install "neurostats~={local}"')
    if compatible(local, server):
        return None
    versions = f"{name} has neurostats {server}, this computer has {local}."
    newer = _parts(server)
    if newer is not None and newer[:2] > _parts(local)[:2]:
        # cmd.exe reads double quotes only.
        here = subprocess.list2cmdline([sys.executable]) if _WINDOWS else shlex.quote(sys.executable)
        return failed("outdated_local", f"{versions} Update it on this computer: in a terminal here, run:",
                      f'{here} -m pip install -U "neurostats~={server}"')
    return failed("outdated", f"{versions} Update it on the server: log in with ssh {name} and run:",
                  f'{_shown(python)} -m pip install -U "neurostats~={local}"')


class Connection:
    """The connection and its state: ``"idle"``, ``"connecting"``,
    ``"connected"`` (``url``, ``version`` and ``warning`` are set),
    ``"reconnecting"``, ``"stopped"`` (the app on the server has ended) or
    ``"failed"`` (``error``). A failed check of the server also sets
    ``reason`` (``"no_python"``, ``"old_python"``, ``"unsupported_os"``,
    ``"missing"``, ``"outdated"``, ``"outdated_local"``) and, when an install
    fixes it, ``install``: the command and where ``error`` says to run it."""

    def __init__(self, folder: Path):
        self._folder = folder
        # Guards the fields below, and wakes whoever waits for an answer or a pause.
        self._changed = threading.Condition()
        self._state: dict = {"state": "idle"}
        self._prompt: str | None = None
        self._answer: str | None = None
        self._cancelled = False
        self._stop = False
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._key = ""
        # One connect or disconnect at a time: the server answers requests on
        # several threads, and a second Connect would leave an ssh loop unstopped.
        self._switch = threading.RLock()

    def state(self) -> dict:
        with self._changed:
            return {**self._state, "prompt": self._prompt}

    def is_key(self, key: str) -> bool:
        return bool(self._key) and secrets.compare_digest(key.encode(), self._key.encode())

    def connect(self, host: str, user: str, python: str, folder: str, app_url: str, token: str) -> None:
        """Starts to connect and returns at once. ``folder``: where a new app
        on the server opens, ``""`` for the home folder. ``app_url`` and
        ``token``: of this app, for the questions of ssh and the way back."""
        host, user = host.strip(), user.strip()
        # ssh would read a leading dash as an option.
        if not host or host.startswith("-") or user.startswith("-"):
            raise ValueError("give the name of a server")
        with self._switch:
            self.disconnect()
            self._key = secrets.token_urlsafe(24)
            name = f"{user}@{host}" if user else host
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            env = {**os.environ, "SSH_ASKPASS": str(self._launcher()), "SSH_ASKPASS_REQUIRE": "force",
                   "NEUROSTATS_ASKPASS_PORT": app_url.rpartition(":")[2], "NEUROSTATS_TOKEN": token}
            self._stop = self._cancelled = False
            self._state = {"state": "connecting", "host": name}
            back = f"{app_url}/disconnect?{urlencode({'key': self._key})}"
            self._thread = threading.Thread(target=self._keep, args=(name, python, folder.strip(), port, env, back), daemon=True)
            self._thread.start()

    def disconnect(self) -> None:
        """Ends the ssh process. The app on the server goes on."""
        with self._switch:
            with self._changed:
                self._stop = True
                self._changed.notify_all()
                if self._proc is not None:
                    self._proc.terminate()
            if self._thread is not None:
                self._thread.join(10)
                self._thread = None
            self._key = ""
            self._state = {"state": "idle"}

    # --- the questions of ssh

    def ask(self, prompt: str) -> str | None:
        """Waits for the user's answer to ``prompt``; ``None`` when they
        cancel, or when the connection has ended."""
        with self._changed:
            if self._cancelled or self._proc is None:
                return None
            self._prompt, self._answer = prompt, None
            self._changed.wait_for(lambda: self._prompt is None)
            answer, self._answer = self._answer, None
            return answer

    def answer(self, answer: str | None) -> None:
        """Answers the question that waits; ``None`` cancels."""
        with self._changed:
            if self._prompt is not None:
                self._cancelled |= answer is None
                self._prompt, self._answer = None, answer
                self._changed.notify_all()

    def _launcher(self) -> Path:
        """The file ssh runs for a question: `SSH_ASKPASS` takes no arguments."""
        windows = os.name == "nt"
        path = self._folder / ("askpass.cmd" if windows else "askpass")
        run = f'@"{sys.executable}" -m neurostats._askpass %*' if windows else (
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m neurostats._askpass "$@"\n')
        path.write_text(run)
        path.chmod(0o700)
        return path

    # --- the connection, in a thread of its own

    def _keep(self, name, python, folder, port, env, back) -> None:
        """Connects, and connects again after a drop."""
        tries, joined = 0, False
        while True:
            end = self._once(name, python, folder, port, env, back)
            if self._stop:
                return
            if self._state["state"] == "connected":
                tries, joined = 0, True
            if end.pop("final", False) or not joined:
                self._state = {**end, "host": name}
                return
            self._state = {**self._state, "state": "reconnecting"}
            with self._changed:
                if self._changed.wait_for(lambda: self._stop, _WAITS[min(tries, len(_WAITS) - 1)]):
                    return
            tries += 1

    def _once(self, name, python, folder, port, env, back) -> dict:
        """One ssh process, until it ends. Returns the state it ended in, with
        ``final`` when a new try would not change it."""
        link = f"/tmp/neurostats-{secrets.token_hex(8)}.sock"
        py = _in_sh(python)
        # The app starts only after the answer `go` to the check.
        script = (f'{py} -c {shlex.quote(_CHECK)} && read go && [ "$go" = go ] && '
                  f"exec {py} -m neurostats --attach {link}")
        if folder:
            script = f"cd {_in_sh(folder)} && {script}"
        cmd = [os.environ.get("NEUROSTATS_SSH") or "ssh",
               "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
               # A shared connection would keep the forward after this process has ended.
               "-o", "ControlPath=none",
               "-L", f"127.0.0.1:{port}:{link}", "--", name,
               # The login shell may be any shell; all of them read one quoted argument alike.
               "sh -c " + shlex.quote(script)]
        with self._changed:
            if self._stop:
                return {}
            try:
                # Ctrl+C in the terminal goes to the app, which then ends ssh.
                self._proc = proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                     stderr=subprocess.PIPE, env=env, text=True,
                                                     encoding="utf-8", errors="replace")
            except OSError as exc:
                return {"state": "failed", "error": f"ssh could not be started: {exc}", "final": True}
        said = collections.deque(maxlen=20)
        errors = threading.Thread(target=said.extend, args=(proc.stderr,), daemon=True)
        errors.start()
        found, end, checked = {"version": None, "warning": None}, {}, False
        for line in proc.stdout:
            word, _, rest = line.strip().partition(" ")
            if word == "NEUROSTATS_CHECK":
                checked = True
                end = _check(json.loads(rest), name, python) or {}
                with contextlib.suppress(OSError):
                    if end:
                        proc.stdin.close()
                    else:
                        proc.stdin.write("go\n")
                        proc.stdin.flush()
            elif word == "NEUROSTATS":
                found["version"] = rest
            elif word == "NEUROSTATS_WARNING":
                found["warning"] = rest
            elif word == "NEUROSTATS_NODE":
                end = {"state": "failed", "error": f"The app is running on {rest}. Connect to that node.", "final": True}
            elif word == "NEUROSTATS_STOPPED":
                end = {"state": "stopped", "final": True}
            elif m := re.fullmatch(r"http://127\.0\.0\.1:0/\?token=([\w-]+)", word):
                query = urlencode({"token": m[1], "banner": name, "back": back})
                self._state = {"state": "connected", "host": name, "url": f"http://127.0.0.1:{port}/?{query}", **found}
        proc.wait()
        # A helper of ssh may keep the pipe open for longer than ssh runs.
        errors.join(2)
        with self._changed:
            with contextlib.suppress(OSError):
                proc.stdin.close()
            self._proc = None
            self._prompt = self._answer = None
            self._changed.notify_all()
        if end:
            return end
        error = "".join(said).strip()
        if self._cancelled:
            return {"state": "failed", "error": "Cancelled", "final": True}
        # 127: not found, 126: not a program; ssh's own failures are 255.
        if not checked and proc.returncode in (126, 127):
            return {"state": "failed", "reason": "no_python", "final": True,
                    "error": f"No Python at {python} on {name}. Give the path of a Python on the server."}
        if "Permission denied (" in error:
            return {"state": "failed", "error": f"The login failed.\n{error}", "final": True}
        return {"state": "failed", "error": error or f"ssh has ended with code {proc.returncode}"}
