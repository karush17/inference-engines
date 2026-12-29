
import yaml

from dataclasses import dataclass, fields
from pathlib import Path


# requests = [
#     "What is 2 + 2? First provide your answer, then explain it.",
#     "Provide a summary of the life of napoleon."
# ]

requests = [
    "What is 2 + 2? First provide your answer, then explain it.",
    "Provide a summary of the life of napoleon.",
    "What is 7 + 8? Only provide the answer.",
    "What your favourite books?"
]

@dataclass
class Request:
    rid: int
    input_text: str
    output_text: str = ""
    spec: bool = False
    rate: float = 0.0
    reason: str = ""


@dataclass
class Config:
    draft_model: str
    verifier_model: str
    spec_steps: int
    temperature: float
    max_new_tokens: int
    batch_size: int
    compute_bound_batch_size: int
    acceptance_threshold: float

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


