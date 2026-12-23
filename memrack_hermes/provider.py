"""Memory-provider shell of the bridge: a fresh instance per memory manager."""

from __future__ import annotations

from hermes_sdk.providers import MemoryProvider


class MemrackProvider(MemoryProvider):
    """The Hermes memory-manager slot for memrack.

    The prototype registers the slot and records the session binding. Own tools
    stay on the plugin declaration; prefetch and turn hooks arrive with the WM
    stage, so this shell only keeps the provider contract satisfied.
    """

    name = "memrack-dev"

    def __init__(self) -> None:
        self._session_id = ""
        self._hermes_home = None
        self._platform = ""

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._hermes_home = kwargs.get("hermes_home")
        self._platform = str(kwargs.get("platform") or "")

    def get_tool_schemas(self) -> list[dict]:
        return []
