"""memrack_hermes — Hermes SDK bridge over memrack_core (dev prototype).

One declaration-declared plugin: the memory-provider shell plus the core's
explicit search exposed as tools. Hermes code enters only through
``hermes_sdk`` (no ``plugins.*`` / ``agent.*`` / ``hermes_cli.*`` imports), so
the package validates under ``hermes plugins validate --require-sdk``.

Per-activation state lives in one service object that ``@plugin.setup`` binds
to the serving profile home; tools and the provider read it through that
object.
"""

from __future__ import annotations

from typing import Annotated

from hermes_sdk import Plugin, SetupContext, ToolCall, ToolParams
from pydantic import Field

from .provider import MemrackProvider
from .rack import RackService

__version__ = "0.1.0-tech"

plugin = Plugin()

_service = RackService()


class SearchParams(ToolParams):
    """Arguments of one explicit rack search."""

    query: Annotated[str, Field(description="Search text; tokens match with OR and rank by bm25")]
    mode: str = "all"
    backend: str | None = None
    limit: int = 8


@plugin.setup
def _setup(ctx: SetupContext) -> None:
    """Bind the serving profile home; the rack is built lazily from it."""
    _service.bind(ctx.services.profile_home)


@plugin.tool
def memrack_search(ctx: ToolCall, params: SearchParams) -> dict:
    """Search the memrack rack: one merged answer over every backend and mode its cards carry."""
    return _service.search(params.query, mode=params.mode,
                           backend=params.backend, limit=params.limit)


@plugin.tool
def memrack_status(ctx: ToolCall) -> dict:
    """Show the rack: backend cards, their search modes and the bridge version."""
    answer = _service.status()
    answer["version"] = __version__
    return answer


plugin.memory(MemrackProvider)
