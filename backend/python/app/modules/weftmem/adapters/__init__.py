"""WeftMem adapters that speak the host backend.

Everything in this subpackage may import PipesHub; ``app/modules/weftmem``
itself may not, so the engine stays usable from a harness with no backend
(``tests/unit/modules/weftmem/test_import_boundary.py`` keeps it that way).
Imports stay lazy here: importing the package must not pull in a store.
"""
