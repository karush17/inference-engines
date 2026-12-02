
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid
from typing import Dict, List, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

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


def build_app(engine: LLMEngine):
    app = FastAPI()
    loop_ = EngineLoop(engine)
    app.state_engine_loop = loop_

    def params_from(body: dict) -> SamplingParams:
        stop = body.get("stop")
        return SamplingParams(
            temperature=body.get("temperature", 1.0), top_k=body.get("top_k", 0), top_p=body.get("top_p", 1.0),
            repetition_penalty=body.get("repetition_penalty", 1.0), max_tokens=body.get("max_tokens", 64),
            seed=body.get("seed"), stop=[stop] if isinstance(stop, str) else stop,
            ignore_eos=body.get("ignore_eos", False))

    @app.get("/health")
    async def health():
        return {"free_blocks": engine.num_free_blocks, "total_blocks": engine.cache.num_blocks}

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        try:
            rid, q = loop_.submit(body["prompt"], params_from(body))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code = 400)
        created = int(time.time())

        def chunk(text, reason):
            return {
                "id": rid, "object": "text_completion",
                "created": created, "choice": [{"index": 0, "text": text, "finish_reason": reason}]
            }

        if not body.get("stream", False):
            text, reason = "", None
            try:
                while True:
                    out = await q.get()
                    text += out.text
                    if out.finished:
                        reason = out.finish_reason
                        break
            except asyncio.CancelledError:
                loop_.abort(rid)
                raise
            return chunk(text, reason)

        async def sse():
            finished = False
            try:
                while True:
                    out = await q.get()
                    if out.text or out.finished:
                        yield f"data: {json.dumps(chunk(out.text, out.finish_reason))}\n\n"
                    if out.finished:
                        finished = True
                        yield "data: [DONE]\n\n"
                        return
            finally:
                if not finished:
                    loop_.abort(rid)

        return StreamingResponse(sse(), media_type = "text/event_stream")

    return app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True)
    ap.add_argument("--port", type = int, default = 8000)
    ap.add_argument("--block_size", type = int, default = 16)
    ap.add_argument("--kv-gb", type = float, default = 2.0)
    ap.add_argument("--max-num-seqs", type = int, default = 64)
    a = ap.parse_args()
    import uvicorn
    engine = LLMEngine.from_pretrained(a.model, block_size = a.block_size, kv_cache_bytes = int(a.kv_gb * 2**30),
                                       max_num_seqs = a.max_num_seqs)
    uvicorn.run(build_app(engine), host = "0.0.0.0", port = a.port)

if __name__ == "__main__":
    main()


