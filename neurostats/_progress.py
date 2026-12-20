"""Progress bars for reading maps and for the permutation draws. A ``tqdm`` bar
by default; the app replaces ``make`` with its own in the Python that runs the
parts.
``TQDM_DISABLE=1`` turns the ``tqdm`` bars off."""

from __future__ import annotations

import contextlib

_open = False


@contextlib.contextmanager
def _tqdm(total, what):
    from tqdm.auto import tqdm

    with tqdm(total=total, desc=what, delay=1,
              bar_format="{desc}: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]") as t:
        yield lambda done: t.update(done - t.n)


make = _tqdm


@contextlib.contextmanager
def bar(total, what: str):
    """A bar over ``total`` steps; yields ``show(done)``, which sets the steps
    done. Inside another bar it yields a ``show`` that does nothing, so a run
    that calls another run (``bca`` calls ``mean_test``) shows one bar."""
    global _open
    if _open:
        yield lambda done: None
        return
    _open = True
    try:
        with make(total, what) as show:
            yield show
    finally:
        _open = False


@contextlib.contextmanager
def draws(what: str, fixed: float):
    """A bar for a run of draws; yields ``tick(done, total)`` for the compiled
    run. The work before the first draw is the first ``fixed`` of the bar:
    0.01 for ``fwe`` and ``tfce``, 0.02 for ``bca``, from timing both on the
    example data at 5000 draws."""
    with bar(1.0, what) as show:
        yield lambda done, total: show(fixed + (1 - fixed) * done / total)
        show(1.0)
