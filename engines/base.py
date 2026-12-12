from typing import Protocol, runtime_checkable
from engine import Request


@runtime_checkable
class Engine(Protocol):
    async def prefill(self, request: Request) -> None: ...
    async def decode_step(self, requests: list[Request]) -> list[Request]: ...
