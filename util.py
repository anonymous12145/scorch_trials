"""
util.py
-------
Small helpers for the Maze Runner projects.

You do NOT need to edit this file. You will mostly need raiseNotDefined.
"""

import inspect
import math


class NotImplementedYet(Exception):
    """Raised by functions that the student still has to implement."""


def raiseNotDefined():
    """Call this in functions you have not implemented yet."""
    caller = inspect.stack()[1]
    raise NotImplementedYet(
        "Method not implemented: %s (line %d of %s)"
        % (caller.function, caller.lineno, caller.filename)
    )


def mean(values):
    """The average of a non-empty list of numbers."""
    return sum(values) / float(len(values))


def logSumExp(logValues):
    """
    Returns log(exp(a) + exp(b) + ...) for the numbers in logValues, without
    underflow: exp(-2000) is 0.0 in floating point, but logSumExp([-2000,
    -2001]) is still about -1999.69.
    """
    top = max(logValues)
    if top == -math.inf:
        return -math.inf
    return top + math.log(sum(math.exp(v - top) for v in logValues))
