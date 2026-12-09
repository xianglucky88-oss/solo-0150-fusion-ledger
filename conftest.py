"""Root pytest configuration shim.

Ensures the repository root (which contains the ``fusionledger`` package) is
on ``sys.path`` when the deferred grading suite is collected from
``tests/`` without an installed package.  This file intentionally defines no
fixtures; the library itself depends only on the Python standard library.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
