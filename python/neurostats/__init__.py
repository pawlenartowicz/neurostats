"""neurostats — TFCE and permutation inference over masked volumes and graphs.

Mask the data once with :class:`BrainData` and run its methods; each returns
a :class:`Result` (``bca`` a :class:`BcaResult`). :func:`min_p_value` combines results that share their
draws, and :func:`summary` lists results as rows of a table.
"""

from importlib.metadata import version as _version

from ._bca import BcaResult
from ._brain import BrainData
from ._result import Result, min_p_value, summary
from ._tfce import Domain, grid_and_weights, tfce

__version__ = _version("neurostats")
__all__ = [
    "BrainData",
    "Result",
    "BcaResult",
    "Domain",
    "min_p_value",
    "summary",
    "tfce",
    "grid_and_weights",
    "__version__",
]
