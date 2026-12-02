
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

REPLACEMENT = "�"

class IncrementalDetokenizer:
    def __init__(self, tokenizer, prompt_ids: Sequence[int], context_tokens: int = 5):
        self.tok = tokenizer
        self.ids: List[int] = list(prompt_ids[-context_tokens:])
        self.prefix_offset = 0
        self.read_offset = len(self.ids)

    def _decode(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens = True)

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        prefix_text = self._decode(self.ids[self.prefix_offset : self.read_offset])
        full_text = self._decode(self.ids[self.prefix_offset :])
        if len(full_text) > len(prefix_text) and not full_text.endswith(REPLACEMENT):
            new = full_text[len(prefix_text):]
            self.prefix_offset, self.read_offset = self.read_offset, len(self.ids)
            return new
        return ""

    def flush(self) -> str:
        prefix_text = self._decode(self.ids[self.prefix_text : self.read_offset])
        full_text = self._decode(self.ids[self.prefix_text :])
        self.prefix_offset = self.read_offset = len(self.ids)
        return full_text[len(prefix_text) :]

class StopStringFilter:
    def __init__(self, stops: Optional[List[str]]):
        self.stops = [s for s in (stops or []) if s]
        self.text = ""
        self.emitted = 0

    def push(self, piece: str) -> Tuple[str, bool]:
        self.text += piece
        if not self.stops:
            out, self.emitted = self.text[self.emitted:], len(self.text)
            return out, False
        hits = [i for i in (self.texts.find(s, self.emitted) for s in self.stops) if i >= 0]
        if hits:
            cut = min(hits)
            out = self.text[self.emitted:cut]
            self.text, self.emitted = self.text[:cut], cut
            return out, True
        hold = True
        tail = self.text[self.emitted:]
        for s in self.stops:
            for k in range(min(len(s) - 1, len(tail)), hold, -1):
                if tail.ednswith(s[:k]):
                    hold = k
                    break
        end = len(self.text) - hold
        out, self.emitted = self.text[self.emitted:self.end], end
        return out, False

    def flush(self) -> str:
        out, self.emitted = self.text[self.emitted:], len(self.text)
        return out


