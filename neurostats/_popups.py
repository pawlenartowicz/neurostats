"""What the popups of the app ask the server: the code of a part from its
settings and back, the images a pattern finds, the columns of a table, and the
folders of this computer."""

from __future__ import annotations

import ast
import functools
import os
import re

import numpy as np

from . import files

# The methods that run their own inference: no correction to pick.
_TESTS = ("bca", "mean_test")


def code_for(part: int, s: dict) -> str:
    """The code of part 1 (brain data), 2 (behaviour) or 4 (analysis) from the
    settings of its popup."""
    if part == 1:
        keep = ("mask", s["mask"]) if s.get("mask") else ("mean_above", s["mean_above"])
        return "brain = ns.files.volume" + _args([s["root"], s["pattern"]], [keep])
    if part == 2:
        confounds = [("confounds", s["confounds"])] if s["confounds"] else []
        return "behavior = ns.files.behavior" + _args(
            [s["path"]], [("id", s["id"]), ("score", s["score"]), *confounds])
    # Code without one of these uses the default of the call.
    options = [(k, s[k]) for k in ("radius_mm", "n_perm", "seed") if k in s]
    if s["method"] in _TESTS:
        return f"res = brain.{s['method']}" + _args([], options, first="behavior")
    if s["method"] != "glm":
        raise ValueError(f"unknown method {s['method']!r}")
    mean = ", mean_as_confound=True" if s.get("mean_as_confound") else ""
    fit = f"res = brain.{s['method']}(behavior{mean})"
    if s["correction"] == "fdr":
        return fit + ".fdr()"
    if s["correction"] not in ("tfce", "fwe"):
        raise ValueError(f"unknown correction {s['correction']!r}")
    return f"{fit}.{s['correction']}" + _args([], options)


def _args(values: list, named: list, first: str | None = None) -> str:
    """The arguments of a call, one per line. ``repr`` quotes every value, so
    any path or column name gives valid code."""
    lines = [*([first] if first else []), *map(repr, values), *(f"{k}={v!r}" for k, v in named)]
    return "(\n" + "".join(f"    {line},\n" for line in lines) + ")"


def parse(part: int, code: str) -> dict:
    """The settings that make :func:`code_for` write ``code``; ``{}`` for no
    code and ``{"custom": True}`` for any other code."""
    if not code.strip():
        return {}
    try:
        s = _settings(part, ast.parse(code))
        # Writing the settings out again decides: an argument the popup does
        # not know would be lost when it writes the part.
        if ast.dump(ast.parse(code_for(part, s))) == ast.dump(ast.parse(code)):
            return s
    except (SyntaxError, ValueError, KeyError, IndexError, AttributeError, TypeError):
        pass
    return {"custom": True}


def _settings(part: int, tree: ast.Module) -> dict:
    call = tree.body[0].value
    named = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    if part in (1, 2):
        values = [ast.literal_eval(a) for a in call.args]
        if not isinstance(named.get("confounds", []), (list, tuple)):
            raise ValueError("one name as confounds is not what the popup writes")
        return {**dict(zip(("root", "pattern") if part == 1 else ("path",), values)),
                **({"confounds": []} if part == 2 else {}), **named}
    if call.func.attr in _TESTS:
        return {"method": call.func.attr, **named}
    fit = call.func.value
    return {"method": fit.func.attr, "correction": call.func.attr,
            **{k.arg: ast.literal_eval(k.value) for k in fit.keywords}, **named}


def _guess(paths: list[str]) -> tuple[str, list[str]]:
    """A pattern for the images in ``paths``, and the patterns of each map
    when a subject has several (else ``[]``; the pattern is then the first).

    The paths are cut into folder and file names, and these into runs of
    digits and of other text. The images with the most common layout and
    extension are compared run by run; on a tie, those with digits in their
    path. Next runs that vary join into one part when one fixes the other
    (``01a``, ``02b``, ``03``). The part with the most values is the id; on a
    tie the one with the shortest values, then the nearest to the file name.
    A part that holds the id in every image (``map<id>``) gets ``<id>`` too.
    The parts left that vary make the map when an id has more than one image
    (``wap1<id>``, ``wap2<id>``), else ``*``. ``**/<id>`` when nothing varies."""
    layouts = {}
    for path in paths:
        m = path.endswith((".nii", ".nii.gz")) and re.fullmatch(r"(.+?)(\.nii(?:\.gz)?)", path)
        if m:
            runs = [re.split(r"(\d+)", name) for name in m[1].split("/")]
            # shortcut: a stray image with the same layout and extension joins the group; fine for one study folder.
            layouts.setdefault((tuple(map(len, runs)), m[2]), []).append((runs, m[2]))
    if not layouts:
        return "**/<id>", []
    group = max(layouts.values(), key=lambda g: (len(g), any(r.isdigit() for name in g[0][0] for r in name)))

    # A part is the runs j to k of name i.
    def at(image, part):
        i, j, k = part
        return "".join(image[0][i][j:k])

    @functools.cache
    def values(part):
        return {at(image, part) for image in group}

    parts = []
    for i, name in enumerate(group[0][0]):
        j = 0
        while j < len(name):
            k = j + 1
            while (k < len(name) and len(values((i, k - 1, k))) > 1 and len(values((i, k, k + 1))) > 1
                   and len(values((i, j, k + 1))) == max(len(values((i, j, k))), len(values((i, k, k + 1))))):
                k += 1
            parts.append((i, j, k))
            j = k
    varying = [part for part in parts if len(values(part)) > 1]
    if not varying:
        return "**/<id>", []
    id_part = max(reversed(varying), key=lambda part: (len(values(part)), -sum(map(len, values(part)))))
    named, rest = {id_part: "<id>"}, []
    for part in varying:
        forms = {at(image, part).replace(at(image, id_part), "<id>") for image in group}
        if part != id_part and len(forms) == 1 and "<id>" in next(iter(forms)):
            named[part] = forms.pop()
        elif part != id_part:
            rest.append(part)

    def pattern(image, extra):
        names = [[] for _ in image[0]]
        for part in parts:
            names[part[0]].append({**named, **extra}.get(part, at(image, part)))
        return "/".join(map("".join, names)) + image[1]

    def which(image):
        return tuple(at(image, part) for part in rest)

    if not rest or len(values(id_part)) == len(group):
        return pattern(group[0], dict.fromkeys(rest, "*")), []
    maps = [pattern(next(image for image in group if which(image) == key), {}) for key in sorted(map(which, group))]
    return maps[0], list(dict.fromkeys(maps))


class Images:
    """The images below the folder of the Brain data popup. The list of its
    files is kept, because a walk through a large folder takes seconds and the
    popup asks again for every rule; a new walk ends the one before it."""

    def __init__(self):
        self._walks = 0
        self._kept: tuple = (None, [])

    def _paths(self, root: str, again: bool) -> list[str]:
        if not again or self._kept[0] != root:
            self._walks += 1
            mine = self._walks
            self._kept = root, files._paths(root, stop=lambda: self._walks != mine)
        return self._kept[1]

    def find(self, root: str, pattern: str, again: bool = False) -> dict:
        """What ``pattern`` finds below ``root``: ``n`` images, the first 5
        ``ids``, the ``first`` path, ``error`` (the reason it does not work, or
        ``None``), and ``example``, some image below ``root``. An empty
        ``pattern`` is replaced by the one :func:`_guess` makes, given back
        as ``guess``, with ``maps``, its patterns of each map when a subject
        has several. ``again``: the files of the last walk will do."""
        paths = self._paths(root, again)
        example = next((p for p in paths if p.endswith((".nii", ".nii.gz"))), None)
        out = {"n": 0, "ids": [], "first": None, "error": None, "example": example, "guess": None, "maps": []}
        if not pattern:
            pattern, out["maps"] = _guess(paths)
            out["guess"] = pattern
        try:
            found = files._find(root, pattern, paths)
        except ValueError as exc:
            return {**out, "error": str(exc)}
        return {**out, "n": len(found), "ids": list(found)[:5], "first": next(iter(found.values()))}

    def table(self, path: str, root: str | None, pattern: str | None) -> dict:
        """The ``columns`` of a table, each with its ``name``; ``images``, the
        number of its values that are the id of an image (``None`` when no
        images are chosen); and what :func:`_summary` says of it. Also the
        number of rows ``n``."""
        header, rows = files._read_table(path)
        ids = None
        if root and pattern:
            try:
                ids = files._find(root, pattern, self._paths(root, True))
            except ValueError:
                pass
        return {"n": len(rows), "columns": [
            {"name": name, **_summary([row[k] for row in rows]),
             "images": None if ids is None else len({row[k] for row in rows} & ids.keys())}
            for k, name in enumerate(header)]}


def _summary(cells: list[str]) -> dict:
    """``number``, true when the column is read as numbers (as
    ``files.behavior`` reads it); ``levels``, its number of distinct values
    that are not missing; and ``about``, one line for a person: the range of
    numbers, or the most common texts with their counts, and the missing
    cells."""
    column = files._column(cells)
    if isinstance(column, list):
        seen = [c for c in column if c is not None]
        counts = sorted(((seen.count(v), v) for v in set(seen)), key=lambda c: (-c[0], c[1]))
        about = ", ".join(f"{v} ({n})" for n, v in counts[:5]) + (" …" if len(counts) > 5 else "")
        if len(counts) > 2:
            about = f"{len(counts)} values: {about}"
        number, levels = False, len(counts)
    else:
        seen = column[~np.isnan(column)]
        levels = len(np.unique(seen))
        about = f"{seen.min():g} to {seen.max():g} · {levels} values" if levels else "no numbers"
        number = True
    missing = len(cells) - len(seen)
    return {"number": number, "levels": levels, "about": about + (f" · {missing} missing" if missing else "")}


def listing(path: str | None) -> dict:
    """The folders and files of the folder ``path`` (for ``None``, the folder
    the app was opened in), without hidden ones. A relative ``path`` is below
    that folder."""
    path = os.path.abspath(os.path.expanduser(path or "."))
    # `isdir` is false for a link into a folder that may not be entered.
    shown = sorted((n, os.path.isdir(os.path.join(path, n))) for n in os.listdir(path) if not n.startswith("."))
    return {"path": path, "parent": os.path.dirname(path),
            "folders": [n for n, is_dir in shown if is_dir], "files": [n for n, is_dir in shown if not is_dir]}
