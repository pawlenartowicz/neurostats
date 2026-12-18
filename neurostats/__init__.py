"""neurostats — TFCE and permutation inference over masked volumes and graphs.

Put the brain data in a :class:`Volume` and the score and confounds in a
:class:`Behavior`; :mod:`files` makes both from a folder of maps and a table,
and :func:`check_data` shows how their rows pair up. A method of the
``Volume`` fits a model and returns a :class:`Fit`; inference runs after it
(``fit.tfce()``, ``fit.fwe()``, ``fit.fdr()``) and returns :class:`Results`.
``Volume.bca`` returns a :class:`BcaResult`. :func:`min_p_value` combines
tests that share their draws, and :func:`summary` lists results as rows of a
table. :func:`app` opens the same steps as a page in the browser.
"""

from importlib.metadata import version as _version

from . import files
from ._app import app
from .behavior import Behavior, DataCheck, check_data
from .domain import Domain
from .fit import Fit
from .methods.tfce import grid_and_weights, tfce
from .results.bca import BcaResult, BcaTest
from .results.results import Fdr, Fwe, Results, Tfce, min_p_value, summary
from .volume import Volume

__version__ = _version("neurostats")
__all__ = [
    "Volume",
    "Behavior",
    "check_data",
    "DataCheck",
    "Fit",
    "Results",
    "Fwe",
    "Tfce",
    "Fdr",
    "BcaResult",
    "BcaTest",
    "Domain",
    "files",
    "app",
    "min_p_value",
    "summary",
    "tfce",
    "grid_and_weights",
    "__version__",
]
