"""The requests that the local app and the app in the browser both answer:
run the script, look at the result, and what the popups ask."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

from . import _popups
from ._runner import Busy, Runner


class Refused(Exception):
    """A request that gets ``status`` and the message as its answer."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def refusal(exc: Exception) -> tuple[int, str]:
    """The status and the text that answer a request which raised ``exc``."""
    if isinstance(exc, Refused):
        return exc.status, str(exc)
    if isinstance(exc, Busy):
        return 409, str(exc)
    return 400, f"{type(exc).__name__}: {exc}"


class Api:
    """The requests, on the parts of ``runner``. One method per route, named
    ``<method>_<path>``; ``do`` is the body of the request. A subclass adds
    the routes that only its app has."""

    def __init__(self, runner: Runner):
        self.runner = runner
        self.images = _popups.Images()

    def handle(self, method: str, path: str, body: dict) -> dict | Path:
        """The answer to a request: what becomes JSON, or the file to send.
        ``path`` is the one the page asks for, such as ``"state"`` or
        ``"view/view.json"``. Any error means that the request failed;
        :func:`refusal` gives its status and text."""
        if method == "GET" and path == "results.zip":
            return self.results()
        if method == "GET" and path.startswith("view/"):
            return self.view(path.removeprefix("view/"))
        route = getattr(self, f"{method.lower()}_{path}", None)
        if route is None:
            raise Refused(404, "no such route")
        return route(body) or {}

    def get_state(self, do):
        from . import __version__

        # The folder the app was opened in: the script runs there, so its paths are relative to it.
        return {**self.runner.state(), "version": __version__, "cwd": os.getcwd()}

    def post_run(self, do):
        return self.runner.run(do["part"], do["code"], do["imports"])

    def post_clear(self, do):
        return self.runner.clear(do["part"])

    def post_find(self, do):
        return self.images.find(do["root"], do["pattern"], bool(do.get("again")))

    def post_table(self, do):
        return self.images.table(do["path"], do.get("root"), do.get("pattern"))

    def results(self) -> Path:
        try:
            return self.runner.export()
        except Busy:
            raise
        except RuntimeError as exc:
            # The text already starts with the type of the error in the script's Python.
            raise Refused(400, str(exc)) from exc

    def view(self, name: str) -> Path:
        """``view.json`` of the latest ``view()``, or a file it names. ``name``
        must be one of those names, and the file lie in the folder of the view:
        code of the user can change both."""
        folder = self.runner.view_folder()
        if folder is not None:
            # No `view.json` (a view that failed or is being written), or not one that `view()` wrote.
            with contextlib.suppress(OSError, ValueError, TypeError, KeyError, AttributeError):
                view = json.loads((folder / "view.json").read_text(encoding="utf-8"))
                path = (folder / name).resolve()
                background = view.get("background")
                entries = view["maps"] + ([background] if background else [])
                if (name in ("view.json", *(m["file"] for m in entries))
                        and path.parent == folder.resolve() and path.is_file()):
                    return path
        raise Refused(404, "not a file of the view")
