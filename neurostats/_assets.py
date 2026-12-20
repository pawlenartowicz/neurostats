"""The pages of neurostats in the browser: where their files are, and serving
files on localhost. The files ship in the package under ``_pages/``, which
``npm run build`` in ``viewer/`` fills."""

from __future__ import annotations

import os
import secrets
import sys
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


def cache_dir() -> Path:
    """The folder of neurostats in the user's cache folder."""
    home = Path.home()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = home / "Library" / "Caches"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or home / ".cache"
    return Path(base) / "neurostats"


def files(name: str) -> Path:
    """The folder with the files of ``name``, ``"viewer"`` or ``"web"``:
    ``$NEUROSTATS_VIEWER`` or ``$NEUROSTATS_WEB`` when set, else the copy in
    the package. Raises ``RuntimeError`` when the folder is missing."""
    folder = Path(os.environ.get(f"NEUROSTATS_{name.upper()}") or Path(__file__).parent / "_pages" / name)
    if not (folder / "index.html").is_file():
        raise RuntimeError(f"the {name} page is missing from {folder}; in a source checkout, run `npm run build` in viewer/")
    return folder


def open_page(url: str, handler) -> None:
    """Opens ``url``, served by ``handler``, in the browser. The address holds
    a secret, and every user of a computer can read the arguments a browser is
    started with, so the browser gets a one-time code that ``handler`` trades
    for ``url`` once, within a minute."""
    code = secrets.token_urlsafe(16)
    handler.once = {code: (url, time.monotonic() + 60)}
    webbrowser.open(f"{url.split('?')[0]}?once={code}")


class Handler(SimpleHTTPRequestHandler):
    """Serves the folders of ``roots()``, ``{"/prefix/": folder}``, to this
    computer only. A request under another host name gets 403: a web site can
    point its own name at 127.0.0.1 (DNS rebinding), and its scripts could
    then read the answers. Any port is accepted, because a port forwarded over
    SSH arrives with the port of the other side."""

    # Python reads the types of the system, where .js or .json may be missing or wrong.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".css": "text/css", ".json": "application/json", ".woff2": "font/woff2"}

    # The code of ``open_page``: {code: (url, deadline)}.
    once: dict = {}

    def roots(self) -> dict:
        raise NotImplementedError

    def redeem(self) -> bool:
        """Answers ``/?once=CODE`` and returns true: a redirect to the address
        of the code the first time, 403 after."""
        url = urlsplit(self.path)
        code = parse_qs(url.query).get("once", [None])[0]
        if url.path != "/" or code is None:
            return False
        target, deadline = type(self).once.pop(code, (None, 0))
        if target is None or time.monotonic() > deadline:
            self.send_error(403)
            return True
        self.send_response(303)
        self.send_header("Location", target)
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def refused(self) -> bool:
        """Answers 403 and returns true for a request under another host."""
        if self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost"):
            return False
        self.send_error(403)
        return True

    def do_GET(self):
        if not self.refused() and not self.redeem():
            self.send_file()

    def do_HEAD(self):
        self.do_GET()

    def send_file(self) -> None:
        for prefix, folder in sorted(self.roots().items(), key=lambda r: -len(r[0])):
            if self.path.startswith(prefix):
                # The parent class keeps a path inside `directory`, `..` included.
                self.directory, self.path = str(folder), "/" + self.path[len(prefix):]
                return super().do_HEAD() if self.command == "HEAD" else super().do_GET()
        self.send_error(404)

    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass
