from __future__ import annotations

import argparse
import asyncio
import threading
import uuid
from typing import Dict, List, Optional, Union

from engine import LLMEngine
from sampling import SamplingParams

class EngineLoop:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.queues: Dict[str, tuple] = {} # rid -> (loop, asyncio.Queue)
        self.wake = threading.Event()
        self.stopped = False
        self._thread = threading.Thread(target = self._run, daemon = True)
        self._thread.start()

    def submit(self, prompt, params: SamplingParams) -> tuple:
        loop = asyncio.get_running_loop()
        q = asyncio.Queue()
        rid = uuid.uuid4().hex[:12]
        self.queues[rid] = (loop, q)
        self.engine.add_request(prompt, params, request_id = rid)
        self.wake.set()
        return rid, q

    def abort(self, rid: str):
        self.engine.abort(rid)
        self.wake.set()

    def _run(self):
        while not self.stopped:
            if not self.engine.has_unfinished():
                self.wake.wait(timeout = 0.1)
                self.wake.clear()
                continue
            for out in self.engine.step():
                entry = self.queues.get(out.request_id)
                if entry is None:
                    continue
                loop, q = entry
                loop.call_soon_threadsafe(q.put_nowait, out)
                if out.finished:
                    self.queues.pop(out.request_id, None)


def params_from() -> SamplingParams:
    return SamplingParams(
        temperature=1.0, top_k=1, top_p=1.0,
        repetition_penalty=1.0, max_tokens=16,
        seed=12, stop=["stop"],
        ignore_eos=False)

async def run_test(engine: LLMEngine):
    loop = EngineLoop(engine)
    rid, q = loop.submit("2+2?", params_from())
    ans = ""
    while True:
        out = await q.get()
        ans += out.text
        if out.finished:
            break
    print(ans)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True)
    ap.add_argument("--port", type = int, default = 8000)
    ap.add_argument("--block_size", type = int, default = 16)
    ap.add_argument("--kv-gb", type = float, default = 2.0)
    ap.add_argument("--max-num-seqs", type = int, default = 64)
    a = ap.parse_args()
    engine = LLMEngine.from_pretrained(a.model, block_size = a.block_size, kv_cache_bytes = int(a.kv_gb * 2**30),
                                       max_num_seqs = a.max_num_seqs)
    await run_test(engine)

asyncio.run(main())

