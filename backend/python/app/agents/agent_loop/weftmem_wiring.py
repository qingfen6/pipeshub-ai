"""Feature switch for WeftMem long-term memory in chat.

Off by default. The memory_recall context layer is always in the pipeline
(the chat factory and ControlPlane must build the same one) and does nothing
until a run has a memory note, so this switch gates the hooks that recall and
write memory. With it off, chat sends exactly what upstream sends, which is
the "PipesHub without long-term memory" baseline the evaluations use.
"""

from __future__ import annotations

from app.utils.env_utils import env_bool

WEFTMEM_ENV_VAR = "PIPESHUB_ENABLE_WEFTMEM"


def weftmem_enabled() -> bool:
    return env_bool(WEFTMEM_ENV_VAR, default=False)


__all__ = ["WEFTMEM_ENV_VAR", "weftmem_enabled"]
