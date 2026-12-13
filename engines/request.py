from dataclasses import dataclass, field
from engine import Request


@dataclass
class RealRequest(Request):
    prompt_ids: list[int] = field(default_factory=list)
