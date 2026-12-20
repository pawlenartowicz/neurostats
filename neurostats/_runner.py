"""What runs the parts of the app's script, and its handle.

``_Work`` runs them. It keeps one namespace alive between runs, so the brain
data stay in memory. ``Runner`` is the handle: ``ChildRunner`` has the work
done in a child Python and talks to it in JSON lines, ``DirectRunner`` in this
process. The script has six parts:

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
# One array over the limit of the platform is no `MemoryError`: it is a panic
# in the Rust core and a `ValueError` of numpy.
_TOO_LARGE = ("PanicException: capacity overflow", "ValueError: array is too big")


def _fresh() -> dict:
    """The state of a part that has nothing in memory. ``ran``: the code that
    made what is in memory. ``failed``: the error of the last run, and
    ``tried`` the code of that run. ``stale``: My code has changed since.
    ``facts``: what the object is. ``view``: the name of the folder with the
    maps a ``view()`` wrote. ``restored``: read back from disk, not run.
    ``progress``: the share of a bar done while the part runs, else ``None``."""
    return {"ran": None, "failed": None, "tried": None, "stale": False, "facts": None, "output": "",
            "view": None, "restored": False, "progress": None}


# --- the handle -----------------------------------------------------------------


class Busy(RuntimeError):
    """A part is running."""


class Runner:
    """The state of the parts. ``folder``: where the maps to view and to
    export are written. ``advice``: what to do about too little memory, added
    to the error of a part that ran out of it. A subclass carries the messages
    to :meth:`_Work.do` and the replies back."""

    def __init__(self, folder, advice: str):
        self.folder, self.advice = Path(folder), advice
        self._busy = threading.Lock()
        self.running: int | None = None
        self.parts = [_fresh() for _ in NAMES]

    def _exchange(self, message: dict) -> dict:
        """Has ``message`` done, with ``parts`` kept up to date on the way, and
        returns the reply that ends it."""
        raise NotImplementedError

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

    def view_folder(self) -> Path | None:
        """The folder with the maps of the latest ``view()``, if a part still
        has one."""
        folders = [self.folder / f"view-{p['view']}" for p in self.parts if p["view"]]
        # Each view deletes the folders of those before it.
        return next((f for f in folders if f.is_dir()), None)

    def _call(self, message: dict, part: int | None = None, answer: bool = False):
        if not self._busy.acquire(blocking=False):
            raise Busy("a part is running")
        try:
            self.running = part
            reply = self._exchange(message)
        finally:
            self.running = None
            self._busy.release()
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply["answer"] if answer else self.state()

    def _died(self, part: int | None, code_tried: str | None, how: str = "") -> None:
        """Sets the state after the Python that had the objects has ended.
        ``part``: the one that ran; ``how``: more about the end, in brackets."""
        self.parts = [_fresh() for _ in NAMES]
        if part is not None:
            self.parts[part]["failed"] = f"Python stopped{how}, and everything in memory is gone. {self.advice}"
            self.parts[part]["tried"] = code_tried


class ChildRunner(Runner):
    """Runs the parts in a child process. ``keep``: ``None``, or a folder in
    which the child keeps the last ``res``, and from which a new
    ``ChildRunner`` brings it back."""

    def __init__(self, folder, keep=None, *, advice: str):
        super().__init__(folder, advice)
        self._setup = {"path": sys.path, "folder": str(folder), "keep": None if keep is None else str(keep),
                       "advice": advice}
        self._closed = False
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

    def _exchange(self, message: dict) -> dict:
        self._send(message)
        for line in self._proc.stdout:
            reply = json.loads(line)
            self.parts = reply["parts"]
            if reply["done"]:
                return reply
        self._died(self.running, message.get("code"), f" (exit code {self._proc.wait()})")
        if not self._closed:
            self._start()
        return {"error": "Python stopped" if self.running is None else None}


class DirectRunner(Runner):
    """Runs the parts in this process. ``on_state`` is called with each new
    :meth:`Runner.state`, also in the middle of a run. ``hint`` and
    ``stoppable`` are those of :class:`_Work`. ``whole`` is false once an error
    has left the code that runs the parts: the state can then no longer be
    trusted."""

    def __init__(self, folder, on_state, *, advice: str, hint=lambda exc: "", stoppable=lambda on: None):
        super().__init__(folder, advice)
        self._on_state, self.whole = on_state, True
        self._work = _Work({"folder": str(folder), "keep": None, "advice": advice}, self._take, hint, stoppable)

    def outdate(self, name: str) -> dict:
        """To be called when the file or folder ``name`` has been replaced: a
        part whose code names it is then out of date, and one that failed can
        run again."""
        return self._call({"do": "outdate", "name": name})

    def _take(self, reply: dict) -> None:
        self._reply, self.parts = reply, reply["parts"]
        # The reply that ends a run comes while `running` is still set.
        self._on_state({**self.state(), "running": None if reply["done"] else self.running})

    def _exchange(self, message: dict) -> dict:
        # A flag and not an `except`: with the memory full, handling an error can fail too.
        self.whole = False
        self._work.do(message)
        # A run ends with an `error` only when `_Work.run` itself failed: the errors of a part are in its state.
        self.whole = message["do"] != "run" or not self._reply.get("error")
        return self._reply


# --- the work -------------------------------------------------------------------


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

    def reply(message):
        replies.write(json.dumps(message) + "\n")
        replies.flush()

    work = _Work(setup, reply)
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
    """The namespace and the state of the parts. ``setup`` holds ``folder``,
    ``keep`` and ``advice`` as the runners take them. ``send`` is called with
    one reply per change of the state; the one that ends a message has
    ``done``. ``hint`` is called with the exception of a part that failed and
    returns what the user can do about it, or ``""``. ``stoppable`` is called
    with ``True`` before the code of a part runs and with ``False`` after it: a
    ``KeyboardInterrupt`` may come only in between."""

    def __init__(self, setup: dict, send, hint=lambda exc: "", stoppable=lambda on: None):
        import neurostats as ns
        from neurostats import _progress, view
        from neurostats.results.bca import BcaResult

        self.types = {1: ns.Volume, 2: ns.Behavior, 4: (ns.Results, BcaResult)}
        self.data_check = ns.DataCheck
        self.folder = Path(setup["folder"])
        self.keep = None if setup["keep"] is None else Path(setup["keep"])
        self.advice, self.send, self.hint, self.stoppable = setup["advice"], send, hint, stoppable
        self.names = {"__name__": "__main__"}
        self.parts = [_fresh() for _ in NAMES]
        self.running = self.started = False
        self.part = None
        view._in_app = self.view
        _progress.make = self.progress

    def reply(self, done: bool, **more) -> None:
        # Copies: in the same process the receiver would see later changes.
        self.send({"parts": [dict(p) for p in self.parts], "done": done, **more})

    def do(self, message: dict) -> None:
        do, more = message["do"], {}
        try:
            if do == "run":
                self.run(message["part"], message["code"], message["imports"])
            elif do == "clear":
                self.clear(message["part"])
            elif do == "outdate":
                self.outdate(message["name"])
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
                try:
                    self.stoppable(True)
                    self.execute(part, code, imports)
                finally:
                    self.stoppable(False)
        except KeyboardInterrupt:
            error = "Stopped"
        except BaseException as exc:  # sys.exit() in a user's code too
            error = _error(exc)
            too_large = isinstance(exc, MemoryError) or any(text in error for text in _TOO_LARGE)
            hint = self.advice if too_large else self.hint(exc)
            if hint:
                # On the error's own last line, the one that a step of the page shows.
                error = f"{error.removesuffix('.')}. {hint}"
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

    def outdate(self, name: str) -> None:
        # shortcut: a part whose code does not hold the name, such as one that
        # calls a loader of My code, stays up to date; track the reads if it matters.
        forms = name, json.dumps(name, ensure_ascii=False)[1:-1]
        for k, part in enumerate(self.parts):
            if part["ran"] is not None and any(form in part["ran"] for form in forms):
                # The same code would now make something else, so this is no longer the code of any part.
                part["ran"] = f"# before another {name} was chosen\n{part['ran']}"
            elif part["ran"] is None and any(form in (part["tried"] or "") for form in forms):
                self.parts[k] = _fresh()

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
