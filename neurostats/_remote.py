"""The side of "Connect to server" that runs on the server: starts the app
detached from the connection, or finds the one already running. Needs a POSIX
system."""

from __future__ import annotations

import http.client
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import time

from ._app import session_file

# The app writes the time of its session file once a minute. A file older than
# this belongs to an app that is gone.
_FRESH_SECONDS = 300
_START_SECONDS = 60
_LINGER = ("This server stops the app when you disconnect. To keep it running, run "
           "`loginctl enable-linger` on the server.")


def attach(link: str) -> None:
    """Makes ``link`` a link to the socket of this user's app, prints how to
    reach it, and waits until the connection (stdin) or the app ends. The app
    goes on without the connection."""
    import fcntl

    from . import __version__

    folder = session_file().parent
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    child, warning = None, None
    with open(os.open(folder / "lock", os.O_WRONLY | os.O_CREAT, 0o600), "w") as lock:
        # Two connections at the same moment must not start two apps.
        fcntl.flock(lock, fcntl.LOCK_EX)
        session = _running()
        if session is None:
            session, child, warning = _start(folder / "log.txt")
        elif session["version"] != __version__:
            warning = (f"The app already running on this server is neurostats {session['version']}, "
                       f"not the installed {__version__}. To use {__version__}, stop it (Stop app) "
                       "and connect again.")
        elif session.get("cwd") != os.getcwd():
            warning = (f"The app was already running in {session.get('cwd')}, so it stays there. "
                       f"To open it in {os.getcwd()}, stop it (Stop app) and connect again.")
    os.symlink(session["socket"], link)
    try:
        print("NEUROSTATS", session["version"])
        if warning:
            print("NEUROSTATS_WARNING", warning)
        print(f"http://127.0.0.1:0/?token={session['token']}", flush=True)
        while True:
            if select.select([0], [], [], 5)[0] and not os.read(0, 1024):
                return
            if child is not None:
                # An ended child keeps its process id until it is asked for.
                child.poll()
            if not _alive(session["pid"]):
                print("NEUROSTATS_STOPPED", flush=True)
                return
    finally:
        os.unlink(link)


def _running() -> dict | None:
    """The session of the app that runs, or ``None``. Ends this program when
    the app runs on another computer that shares the home folder."""
    path = session_file()
    try:
        session, age = json.loads(path.read_text()), time.time() - path.stat().st_mtime
    except (FileNotFoundError, ValueError):
        return None
    if session["host"] != socket.gethostname():
        if age < _FRESH_SECONDS:
            print("NEUROSTATS_NODE", session["host"], flush=True)
            sys.exit(1)
    elif _answers(session):
        return session
    path.unlink(missing_ok=True)
    return None


def _start(log) -> tuple[dict, subprocess.Popen, str | None]:
    """Starts the app and waits until it answers."""
    cmd, warning = start_command([sys.executable, "-m", "neurostats", "--detached"])
    with open(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        child = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
    end = time.monotonic() + _START_SECONDS
    while time.monotonic() < end and child.poll() is None:
        try:
            session = json.loads(session_file().read_text())
        except FileNotFoundError:
            time.sleep(0.1)
            continue
        if _answers(session):
            return session, child, warning
    if child.poll() is None:
        child.terminate()
    print("The app did not start on the server.\n" + "\n".join(log.read_text().splitlines()[-15:]), file=sys.stderr)
    sys.exit(1)


def _answers(session: dict) -> bool:
    connection = http.client.HTTPConnection("localhost")
    connection.sock = socket.socket(socket.AF_UNIX)
    connection.sock.settimeout(10)
    try:
        connection.sock.connect(session["socket"])
        connection.request("GET", "/api/state", headers={"X-Token": session["token"], "Host": "localhost:0"})
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        # Gone, or the number now belongs to a process of someone else.
        return False
    return True


def start_command(cmd: list[str]) -> tuple[list[str], str | None]:
    """``(command, warning)`` to start ``cmd`` so that it outlives the login.
    systemd ends all processes of a user at logout when ``KillUserProcesses``
    is on. A scope of the user's own manager is spared when that manager
    lingers; turning lingering on is left to the user."""
    kills = _says(["busctl", "get-property", "org.freedesktop.login1", "/org/freedesktop/login1",
                   "org.freedesktop.login1.Manager", "KillUserProcesses"])
    if kills != "b true":
        return cmd, None
    if _says(["loginctl", "show-user", str(os.getuid()), "-p", "Linger"]) == "Linger=yes":
        return ["systemd-run", "--user", "--scope", "--collect", "--quiet", *cmd], None
    return cmd, _LINGER


def _says(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10).stdout.strip()
    except subprocess.TimeoutExpired:
        return None
