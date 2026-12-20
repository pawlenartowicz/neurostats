"""The graphical app: a server on this computer that serves the page, and runs
the parts of the script in a child process (`_runner`) when the page asks."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import signal
import socket
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import _assets, _popups
from ._api import Api, Refused, refusal
from ._connect import Connection
from ._runner import ChildRunner, write_private

# How long an app started by "Connect to server" stays without a page.
_IDLE_SECONDS = 3600


def app(*, port: int = 0, open_browser: bool | None = None) -> None:
    """Opens the neurostats app, a page for brain-behaviour analysis: choose
    the data, run the analysis in this Python, look at the result.

    Starts a server on ``127.0.0.1`` at ``port`` (0: a free one), prints its
    link and serves until Ctrl+C. The link holds a random token, without which
    the app runs nothing and gives out no data, so other users of this
    computer cannot run code through it. ``open_browser``: ``None`` opens the link when there is a
    screen.

    The page ships with the package and works offline.
    """
    serve(port=port, open_browser=open_browser)


def has_screen() -> bool:
    if "SSH_CONNECTION" in os.environ:
        return False
    return not sys.platform.startswith("linux") or any(
        os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY"))


def serve(*, port: int = 0, open_browser: bool | None = None, detached: bool = False) -> None:
    """:func:`app`; with ``detached``, the app that "Connect to server" starts
    on a server: it listens on a Unix socket, keeps the script and the last
    result on disk, and stops by itself."""
    roots = {"/": _assets.files("web"), "/viewer/": _assets.files("viewer")}
    with tempfile.TemporaryDirectory(prefix="neurostats-") as tmp, contextlib.ExitStack() as at_exit:
        keep = None
        if detached:
            keep = session_file().parent
            keep.mkdir(mode=0o700, parents=True, exist_ok=True)
            # An app that is told to end still removes its files.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
        state = _State(roots, Path(tmp), keep)
        at_exit.callback(state.close)

        class Handler(_Handler):
            app = state

        if detached:
            # Not below $TMPDIR: the path of a socket may have about 100 characters.
            path = at_exit.enter_context(
                tempfile.TemporaryDirectory(prefix="neurostats-", dir="/tmp")) + "/app.sock"
            server = _socket_server(path, Handler)
            at_exit.callback(_forget_session, state.token)
            _write_session(path, state.token)
        else:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            state.url = f"http://127.0.0.1:{server.server_port}/?token={state.token}"
            print(state.url, flush=True)
            if has_screen() if open_browser is None else open_browser:
                _assets.open_page(state.url, Handler)
        state.server = server
        at_exit.callback(server.server_close)
        if detached:
            threading.Thread(target=state.watch, daemon=True).start()
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


def _socket_server(path: str, handler):
    import socketserver

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    return Server(path, handler)


def session_file() -> Path:
    """Where the detached app says how to reach it: its host, socket, token,
    process id, version and folder."""
    return _assets.cache_dir() / "remote" / "session.json"


def _server_file() -> Path:
    """The server, user name and Python path of the last connection, when the
    user has asked to save them."""
    return _assets.cache_dir() / "server.json"


def _write_session(path: str, token: str) -> None:
    from . import __version__

    write_private(session_file(), json.dumps({"host": socket.gethostname(), "socket": path, "token": token,
                                              "pid": os.getpid(), "version": __version__, "cwd": os.getcwd()}))


def _forget_session(token: str) -> None:
    with contextlib.suppress(OSError, ValueError):
        if json.loads(session_file().read_text())["token"] == token:
            session_file().unlink()


class _State(Api):
    """What the requests share, and the routes that only a server has."""

    def __init__(self, roots: dict, folder: Path, keep: Path | None):
        super().__init__(ChildRunner(folder, keep, advice="The usual cause is too little memory."))
        self.roots, self.keep = roots, keep
        self.token = secrets.token_urlsafe(24)
        self.url = None
        self.server = None
        self.remote = Connection(folder)
        # Time of the last request with the token, and of the end of the last run.
        self.contact = time.monotonic()

    def close(self) -> None:
        self.remote.disconnect()
        self.runner.close()

    def watch(self) -> None:
        """Stops the app when nothing runs and no page has asked for a while.
        Also renews the time of the session file, the sign for other computers
        of a cluster that this app still runs."""
        idle = float(os.environ.get("NEUROSTATS_IDLE_SECONDS", _IDLE_SECONDS))
        while True:
            time.sleep(min(60, idle / 4))
            with contextlib.suppress(OSError):
                os.utime(session_file())
            if self.runner.running is None and time.monotonic() - self.contact > idle:
                self.server.shutdown()
                return

    # --- the routes

    def post_run(self, do):
        try:
            return super().post_run(do)
        finally:
            self.contact = time.monotonic()

    def post_stop(self, do):
        self.runner.stop()

    def post_list(self, do):
        return _popups.listing(do.get("path"))

    def get_script(self, do):
        self._only(self.keep is not None)
        path = self.keep / "script.json"
        try:
            script = json.loads(path.read_text(encoding="utf-8"))
            codes, imports = script["codes"], script["imports"]
            if (isinstance(codes, list) and len(codes) <= len(self.runner.parts) and isinstance(imports, list)
                    and all(isinstance(x, str) for x in codes + imports)):
                return script
        except FileNotFoundError:
            return {}
        except (ValueError, TypeError, KeyError, RecursionError):
            pass
        # Put aside, so that the page can save a new script and does not lose this one.
        os.replace(path, path.with_name("script.broken.json"))
        return {}

    def put_script(self, do):
        self._only(self.keep is not None)
        write_private(self.keep / "script.json", json.dumps({"codes": do["codes"], "imports": do["imports"]}))

    def post_quit(self, do):
        self._only(self.keep is not None)
        # Not at once, so that the answer still goes out.
        threading.Timer(0.2, self.server.shutdown).start()

    def get_connect(self, do):
        self._only(self.keep is None)
        saved = None
        with contextlib.suppress(OSError, ValueError):
            saved = json.loads(_server_file().read_text(encoding="utf-8"))
        return {**self.remote.state(), "saved": saved}

    def post_connect(self, do):
        self._only(self.keep is None)
        form = {k: do.get(k) or "" for k in ("host", "user", "python", "folder")}
        self.remote.connect(form["host"], form["user"], form["python"] or "python3", form["folder"],
                            f"http://127.0.0.1:{self.server.server_port}", self.token)
        # Kept here: the page has a new port each time, and a browser keeps
        # what a page stores per port.
        if do.get("save"):
            _server_file().parent.mkdir(parents=True, exist_ok=True)
            write_private(_server_file(), json.dumps(form))
        else:
            _server_file().unlink(missing_ok=True)
        return self.get_connect(do)

    def post_disconnect(self, do):
        self._only(self.keep is None)
        self.remote.disconnect()
        return self.get_connect(do)

    def post_askpass(self, do):
        answer = self.remote.ask(do["prompt"])
        if answer is None:
            raise Refused(403, "cancelled")
        return {"answer": answer}

    def post_answer(self, do):
        self.remote.answer(None if do.get("cancel") else do["answer"])

    def _only(self, here: bool) -> None:
        if not here:
            raise Refused(404, "not in this app")


class _Handler(_assets.Handler):
    app: _State

    def roots(self):
        return self.app.roots

    def do_GET(self):
        if self.refused() or self.redeem():
            return
        url = urlsplit(self.path)
        if url.path.startswith("/api/"):
            self.api("GET", url.path)
        elif url.path == "/disconnect":
            self.disconnect(parse_qs(url.query).get("key", [""])[0])
        else:
            self.send_file()

    def do_POST(self):
        if not self.refused():
            self.api("POST", urlsplit(self.path).path)

    def do_PUT(self):
        if not self.refused():
            self.api("PUT", urlsplit(self.path).path)

    def disconnect(self, key: str) -> None:
        """The way back from the page of a server, which does not know the
        token of this app, only the key of its connection."""
        if not self.app.remote.is_key(key):
            return self.send_error(403)
        self.app.remote.disconnect()
        self.send_response(303)
        self.send_header("Location", self.app.url)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def api(self, method: str, path: str) -> None:
        token = self.headers.get("X-Token", "").encode()
        if not secrets.compare_digest(token, self.app.token.encode()):
            return self.send_error(403)
        self.app.contact = time.monotonic()
        status, kind = 200, "application/json"
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            answer = self.app.handle(method, path.removeprefix("/api/"), json.loads(body or b"{}"))
            if isinstance(answer, Path):
                kind = self.guess_type(answer)
                try:
                    data = answer.read_bytes()
                except FileNotFoundError:
                    # A new view deletes the files of the last one.
                    raise Refused(404, "not a file of the view") from None
            else:
                data = json.dumps(answer).encode()
        except Exception as exc:
            # Without an answer the page would take the connection for lost.
            status, message = refusal(exc)
            kind, data = "application/json", json.dumps({"error": message}).encode()
        self.answer(status, kind, data)

    def answer(self, status: int, kind: str, data: bytes) -> None:
        # The page may have gone during a long run; the run counts all the same.
        with contextlib.suppress(ConnectionError):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
