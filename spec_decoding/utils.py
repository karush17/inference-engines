
import yaml
import torch

from dataclasses import dataclass
from pathlib import Path, fields


@dataclass
class Request:
    draft_tokens: torch.Tensor
    draft_logits: torch.Tensor
    spec_steps: int
    temperature: float


@dataclass
class Config:
    draft_model: str
    verifier_model: str
    spec_steps: int
    temperature: float
    pad_token: int
    max_new_tokens: int

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")

        for f in fields(cls):
            if f.type is Path and f.name in raw:
                p = Path(raw[f.name])
                p.mkdir(parents=True, exist_ok=True)
                raw[f.name] = p

        return cls(**raw)


