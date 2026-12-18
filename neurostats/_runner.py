"""The process that runs the parts of the app's script, and its handle.

``Runner`` (in the server's process) starts a child Python and talks to it in
JSON lines. The child keeps one namespace alive between runs, so the brain
data stay in memory. The script has six parts:

    0 My code   1 Brain data   2 Behaviour   3 Check data   4 Analysis   5 Visualise

Parts 1, 2 and 4 must make ``brain``, ``behavior`` and ``res``.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import json
import linecache
import os
import queue
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
import warnings
import zipfile
from pathlib import Path

import numpy as np

NAMES = ("My code", "Brain data", "Behaviour", "Check data", "Analysis", "Visualise")
# The file name of each part in tracebacks.
_FILES = [f"<{name}>" for name in NAMES]
# The object each part makes, and the parts cleared when it runs or is cleared.
_OBJECT = {1: "brain", 2: "behavior", 4: "res"}
_CLEARS = {1: (3, 4, 5), 2: (3, 4, 5), 4: (5,)}


def _fresh() -> dict:
    """The state of a part that has nothing in memory. ``ran``: the code that
    made what is in memory. ``failed``: the error of the last run, and
    ``tried`` the code of that run. ``stale``: My code has changed since.
    ``facts``: what the object is. ``view``: the name of the folder with the
    maps a ``view()`` wrote. ``restored``: read back from disk, not run.
    ``progress``: the share of a bar done while the part runs, else ``None``."""
    return {"ran": None, "failed": None, "tried": None, "stale": False, "facts": None, "output": "",
            "view": None, "restored": False, "progress": None}


# --- in the server's process --------------------------------------------------


class Busy(RuntimeError):
    """A part is running."""


class Runner:
    """The child process and the state of the parts. ``folder``: where the
    child writes the maps to view and to export. ``keep``: ``None``, or a
    folder in which the child keeps the last ``res``, and from which a new
    ``Runner`` brings it back."""

    def __init__(self, folder, keep=None):
        self._setup = {"path": sys.path, "folder": str(folder), "keep": None if keep is None else str(keep)}
        self._busy = threading.Lock()
        self._closed = False
        self.running: int | None = None
        self.parts = [_fresh() for _ in NAMES]
        self._start()
        if keep is not None:
            self._call({"do": "restore"})

    def _start(self) -> None:
        # Not multiprocessing: its spawned child imports the main script
        # again, and a script that ends in `ns.app()` would then start twice.
        code = ("import json, sys; setup = json.loads(sys.argv[1]); sys.path[:] = setup['path']; "
                "from neurostats._runner import child; child(setup)")
        # A group of its own, so that Ctrl+C in the terminal reaches the server only.
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"process_group": 0})
        self._proc = subprocess.Popen([sys.executable, "-c", code, json.dumps(self._setup)],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      encoding="utf-8", **group)

    def state(self) -> dict:
        return {"parts": self.parts, "running": self.running}

    def run(self, part: int, code: str, imports: str) -> dict:
        """Runs ``code`` as ``part`` and returns :meth:`state` when it has
        ended. Raises ``Busy`` while another call runs."""
        return self._call({"do": "run", "part": part, "code": code, "imports": imports}, part)

    def clear(self, part: int) -> dict:
        """Deletes the object and the output of ``part`` and of the parts that
        use it."""
        return self._call({"do": "clear", "part": part})

    def export(self) -> Path:
        """Writes the maps, the result file and the summary of ``res`` as one
        zip and returns its path."""
        return Path(self._call({"do": "export"}, answer=True))

    def stop(self) -> None:
        """Interrupts the part that runs; nothing happens when none does."""
        self._send({"do": "stop"})

    def close(self) -> None:
        """Ends the child, in the middle of a run too."""
        self._closed = True
        with contextlib.suppress(OSError):
            self._proc.stdin.close()
        try:
            self._proc.wait(5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()

    def _send(self, message: dict) -> None:
        with contextlib.suppress(OSError):
            self._proc.stdin.write(json.dumps(message) + "\n")
            self._proc.stdin.flush()

    def _call(self, message: dict, part: int | None = None, answer: bool = False):
        if not self._busy.acquire(blocking=False):
            raise Busy("a part is running")
        try:
            self.running = part
            self._send(message)
            # One line per change of the state; the line that ends the call has `done`.
            for line in self._proc.stdout:
                reply = json.loads(line)
                self.parts = reply["parts"]
                if reply["done"]:
                    break
            else:
                self._died(part, message.get("code"))
                reply = {"error": "Python stopped" if part is None else None}
        finally:
            self.running = None
            self._busy.release()
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply["answer"] if answer else self.state()

    def _died(self, part: int | None, code_tried: str | None) -> None:
        code = self._proc.wait()
        self.parts = [_fresh() for _ in NAMES]
        if part is not None:
            self.parts[part]["failed"] = (f"Python stopped (exit code {code}), and everything in memory is gone. "
                                          "The usual cause is too little memory.")
            self.parts[part]["tried"] = code_tried
        if not self._closed:
            self._start()


# --- in the child -------------------------------------------------------------


def child(setup: dict) -> None:
    """The main loop of the child. Commands come in on stdin and replies go
    out on stdout, one JSON object per line."""
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    commands = os.fdopen(os.dup(0), encoding="utf-8")
    # A print from C code goes to the terminal, not between the replies, and
    # an input() in a user's code gets the end of the file.
    os.dup2(2, 1)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    # A process started in the background of a shell script ignores Ctrl+C.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    work = _Work(setup, replies)
    todo = queue.SimpleQueue()

    def listen():
        import _thread

        for line in commands:
            message = json.loads(line)
            if message["do"] != "stop":
                todo.put(message)
            elif work.running:
                _thread.interrupt_main()
        # The server is gone, or it asked for the end.
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    while True:
        work.do(todo.get())


class _Work:
    """The namespace and the state of the parts."""

    def __init__(self, setup: dict, replies):
        import neurostats as ns
        from neurostats import _progress, view
        from neurostats.results.bca import BcaResult

        self.types = {1: ns.Volume, 2: ns.Behavior, 4: (ns.Results, BcaResult)}
        self.data_check = ns.DataCheck
        self.folder = Path(setup["folder"])
        self.keep = None if setup["keep"] is None else Path(setup["keep"])
        self.replies = replies
        self.names = {"__name__": "__main__"}
        self.parts = [_fresh() for _ in NAMES]
        self.running = self.started = False
        self.part = None
        view._in_app = self.view
        _progress.make = self.progress

    def reply(self, done: bool, **more) -> None:
        self.replies.write(json.dumps({"parts": self.parts, "done": done, **more}) + "\n")
        self.replies.flush()

    def do(self, message: dict) -> None:
        do, more = message["do"], {}
        try:
            if do == "run":
                self.run(message["part"], message["code"], message["imports"])
            elif do == "clear":
                self.clear(message["part"])
            elif do == "export":
                more["answer"] = self.export()
            elif do == "restore":
                self.restore()
        except Exception as exc:
            more["error"] = f"{type(exc).__name__}: {exc}"
        self.reply(True, **more)

    # --- running

    @contextlib.contextmanager
    def progress(self, total, what):
        """``_progress.make`` in the app: the share done goes into the running
        part's ``progress`` and out in a status line, at most every 0.2 s."""
        state, sent = self.parts[self.part], [0.0]

        def show(done):
            now = time.monotonic()
            if now - sent[0] >= 0.2:
                sent[0] = now
                state["progress"] = done / total
                self.reply(False)

        try:
            yield show
        finally:
            state["progress"] = None

    def run(self, part: int, code: str, imports: str) -> None:
        state, out = self.parts[part], io.StringIO()
        error = None
        self.part, self.started = part, False
        self.running = True
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), warnings.catch_warnings():
                self.execute(part, code, imports)
        except KeyboardInterrupt:
            error = "Stopped"
        except BaseException as exc:  # sys.exit() in a user's code too
            error = _error(exc)
        self.settle()

        state = self.parts[part]
        state.update(output=out.getvalue(), failed=error, tried=None if error is None else code)
        if error is None:
            if part == 0 and code != state["ran"]:
                for other in self.parts[1:]:
                    other["stale"] = other["ran"] is not None
            state.update(ran=code, stale=False)
            if part in _OBJECT:
                obj = self.names[_OBJECT[part]]
                # The print of a result is its summary; its repr lists every array.
                state["facts"] = str(obj) if part == 4 else repr(obj)
            if part == 4:
                state["restored"] = False
                self.save(code, imports)
        elif part != 4 and self.started:
            # A failed analysis keeps the `res` of the run before it, and code
            # that never started leaves every object as it was.
            state.update(ran=None, facts=None)
            self.forget(part)

    def settle(self) -> None:
        """Ends the time in which Stop interrupts. The listening thread may
        have seen ``running`` just before, so an interrupt that is still on
        its way is caught here and does not end the child."""
        while True:
            try:
                self.running = False
                time.sleep(0.01)
                return
            except KeyboardInterrupt:
                pass

    def execute(self, part: int, code: str, imports: str) -> None:
        name = _FILES[part]
        # So that a traceback can show the lines.
        linecache.cache[name] = (len(code), None, code.splitlines(True), name)
        tree = ast.parse(code, name)
        # The value of a last line that is an expression is printed, as in a notebook.
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        body = compile(tree, name, "exec")
        value = last and compile(ast.Expression(last.value), name, "eval")
        exec(compile(imports, "<imports>", "exec"), self.names)

        # Nothing is deleted before the syntax and the imports are known to be good.
        self.started = True
        for other in _CLEARS.get(part, ()):
            self.reset(other)
        if part in (1, 2):
            # Two copies of the brain data may not fit in memory.
            self.reset(part)
        self.reply(False)
        before = self.names.get("res")
        try:
            exec(body, self.names)
            if value:
                shown = eval(value, self.names)
                if shown is not None:
                    print(shown)
                # A check that finds a pairing every method refuses fails its part.
                if part == 3 and isinstance(shown, self.data_check) and shown.error is not None:
                    raise _Check(shown.error)
            if part in _OBJECT:
                self.check(part, before)
        except BaseException:
            if part == 4:
                self.names["res"] = before
                if before is None:
                    del self.names["res"]
            raise

    def check(self, part: int, before) -> None:
        name, types = _OBJECT[part], self.types[part]
        obj = self.names.get(name)
        if obj is None or (part == 4 and obj is before):
            raise _Check(f"the code did not make `{name}`")
        if not isinstance(obj, types):
            wanted = " or ".join(t.__name__ for t in (types if isinstance(types, tuple) else (types,)))
            raise _Check(f"`{name}` must be a {wanted}, the code made a {type(obj).__name__}")

    def reset(self, part: int) -> None:
        self.parts[part] = _fresh()
        self.forget(part)

    def forget(self, part: int) -> None:
        if part in _OBJECT:
            self.names.pop(_OBJECT[part], None)
        if part == 4 and self.keep is not None:
            (self.keep / "res.json").unlink(missing_ok=True)

    def clear(self, part: int) -> None:
        for p in (part, *_CLEARS.get(part, ())):
            self.reset(p)

    # --- files

    def view(self, res, background, target) -> None:
        """``view()`` of a result inside the app: the maps go into a new
        folder, whose name the page gets with the state."""
        from neurostats import view

        # Only the latest maps are kept.
        for old in self.folder.glob("view-*"):
            shutil.rmtree(old, ignore_errors=True)
        name = secrets.token_hex(16)
        folder = self.folder / f"view-{name}"
        folder.mkdir()
        view.write(res, folder, background, target)
        self.parts[self.part]["view"] = name

    def export(self) -> str:
        from neurostats import view

        res, folder = self.names["res"], self.folder / "export"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        summary = str(res) + "\n"
        try:
            view.write(res, folder)
            (folder / "view.json").unlink()
        except ValueError as exc:
            # A mean test has no map, and data on a bare Domain no image to write it as.
            summary += f"\nNo maps: {exc}\n"
        res.save(folder / "result.npz")
        (folder / "summary.txt").write_text(summary, encoding="utf-8")
        path = self.folder / "results.zip"
        with zipfile.ZipFile(path, "w") as z:
            for f in sorted(folder.iterdir()):
                z.write(f, f.name)
        return str(path)

    def save(self, code: str, imports: str) -> None:
        """Keeps ``res`` on disk. ``res.json`` is deleted first and written
        last, so a set of files that is not whole is never read back."""
        if self.keep is None:
            return
        from neurostats import _io

        res, index = self.names["res"], self.keep / "res.json"
        try:
            index.unlink(missing_ok=True)
            res.save(self.keep / "res.npz")
            os.chmod(self.keep / "res.npz", 0o600)
            brain = self.names.get("brain")
            background = isinstance(brain, self.types[1])
            if background:
                np.save(self.keep / "background.npy", brain.background_map)
                os.chmod(self.keep / "background.npy", 0o600)
            mask = res.origin is not None
            if mask:
                import nibabel as nib

                nib.save(_io._mask_image(res.origin, "origin"), self.keep / "mask.nii.gz")
                os.chmod(self.keep / "mask.nii.gz", 0o600)
            write_private(index, json.dumps({"code": code, "imports": imports, "mask": mask,
                                             "background": background}))
        except Exception as exc:
            self.parts[4]["output"] += f"The result could not be kept on disk: {exc}\n"

    def restore(self) -> None:
        index = self.keep / "res.json"
        if not index.exists():
            return
        from neurostats import _arrays, _io
        from neurostats.results.bca import BcaResult
        from neurostats.results.results import Results

        state = self.parts[4]
        try:
            kept = json.loads(index.read_text(encoding="utf-8"))
            path = self.keep / "res.npz"
            meta = json.loads(_arrays.load_npz(path, ())[1])
            res = (BcaResult if meta.get("kind") == "bca" else Results).load(path)
            if kept["mask"]:
                import nibabel as nib

                image = nib.load(self.keep / "mask.nii.gz")
                res = dataclasses.replace(res, origin=image)
            if kept["background"]:
                # Not a `Volume`, only what `view()` of the result needs.
                self.names["brain"] = types.SimpleNamespace(
                    background_map=np.load(self.keep / "background.npy"))
        except Exception as exc:
            state["output"] = f"The result of the last session could not be read: {exc}\n"
            return
        self.names["res"] = res
        state.update(ran=kept["code"], facts=str(res), restored=True)


class _Check(Exception):
    """A part ran but did not make its object."""


def _error(exc: BaseException) -> str:
    """The traceback from the user's code on, without the frames of this file."""
    if isinstance(exc, _Check):
        return str(exc)
    # A syntax error names its line; the frames are those of the parser.
    tb = None if isinstance(exc, SyntaxError) and exc.filename in _FILES else exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(exc), exc, tb)).rstrip()


def write_private(path: Path, text: str) -> None:
    """Writes ``text`` to ``path``, readable by the user only; a reader sees
    the old file or the new one, never a part."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
