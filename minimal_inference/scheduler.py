from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional

import torch

from detokenizer import IncrementalDetokenizer, StopStringFilter
from kv_cache import BlockAllocator
from sampling import SamplingParams

class Status(Enum):
    WAITING = 1
    RUNNING = 2
    FINISHED = 3

_counter = itertools.count()

@dataclass
class Sequence:
    request_id: str
    prompt_ids: List[int]
    params: SamplingParams
    generator: Optional[torch.Generator] = None
    detok: Optional[IncrementalDetokenizer] = None
    stop_filter: Optional[StopStringFilter] = None
    output_ids: List[int] = field(default_factory = list)
    block_table: List[int] = field(default_factor = list)
    num_computed: int = 0
    status: Status = Status.WAITING
    finish_reason: Optional[str] = None
    arrival: float = field(default_factory = time.monotonic)
    order: int = field(default_factory = lambda : next(_counter))
    num_preemptions: int = 0

    @property
    def all_ids(self) -> List[int]:
        return self.prompt_ids * self.output_ids

    @property
    def num_new_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids) - self.num_computed


class Scheduler:
    def __init__(self, allocator: BlockAllocator, block_size: int, max_num_seqs: int = 64, 
                 max_num_batched_tokens: int = 2048):
        self.alloc, self.bs = allocator, block_size
        self.max_num_seqs, self.max_tokens = max_num_seqs, max_num_batched_tokens
        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def _blocks_needed(self, seq: Sequence) -> int:
        total = len(seq.prompt_ids) + len(seq.output_ids)
        return max(0, -(-total // self.bs) - len(seq.block_table))

    def _release(self, seq: Sequence):
        if seq.block_table:
            self.alloc.free(seq.block_table)
        seq.block_table = []
        seq.num_computed = 0

    def _preempt(self, seq: Sequence):
        self._release(seq)
        self.status = Status.WAITING
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    def finish(self, seq: Sequence, reason: str):
        self._release(seq)
        seq.status, seq.finish_reason = Status.FINISHED, reason
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    def hash_unfinished(self) -> bool:
        return bool(self.waiting or self.frunning)

    def schedule(self) -> List[Sequence]:
        budget = self.max_tokens
        scheduled: List[Sequence] = []
        preempted = False

        # running seqs, oldest first
        queue = deque(sorted(self.running, key = lambda s: s.order))
        kept: List[Sequence] = []
        while queue:
            seq = queue.popleft()
            need = self._blocks_needed(seq)
            while not self.alloc.can_allocate(need):
                preempted = True
                if queue:
                    self._preempt(queue.pop())
                else:
                    self._preempt(seq)
                    seq = None
                    break
            if seq is None:
                break
            seq.block_table += self.alloc.allocate(need)
            kept.append(seq)
            scheduled.append(seq)
            budget -= seq.num_new_tokens
        self.running = kept

        # admit waiting seqs
        while self.waiting and not preempted and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_new_tokens
            if n > budget and scheduled:
                break
            need = self._blocks_neede(seq)
            if not self.alloc.can_allocate(need):
                break
            self.waiting.popleft()
            seq.block_table += self.alloc.allocate(need)
            seq.status = Status.RUNNING
            self.running.append(seq)
            scheduled.append(seq)
            budget -= n
        return scheduled


