import argparse
import asyncio
import itertools
import uvicorn

from contextlib import asynccontextmanager, suppress
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from utils import Config, Request
from engine import Engine

MAX_WAIT = 0.05
class GenerateBody(BaseModel):
    prompt: str

def run_batch(engine, queries):
    try:
        for query in queries:
            engine.add_query(query)
        engine.process()
        return engine.get_results()
    except Exception as e:
        engine.clear()
        engine.get_results()
        raise

async def worker(engine, pending):
    loop = asyncio.get_running_loop()
    while True:
        items = [await pending.get()]
        deadline = loop.time() + MAX_WAIT
        while len(items) < engine.batch_size:
            try:
                items.append(await asyncio.wait_for(pending.get(), deadline - loop.time()))
            except Exception as e:
                break

        futures = {query.rid: future for query, future in items}
        try:
            results = await asyncio.to_thread(run_batch, engine, [q for q, _ in items])
            for result in results:
                future = futures[result.rid]
                if not future.done():
                    future.set_result(result)
        except Exception as e:
            for future in futures.values():
                if not future.done():
                    future.set_exception(e)


def create_app(cfg):
    @asynccontextmanager
    async def lifespan(app):
        engine = Engine(cfg)
        app.state.pending = asyncio.Queue()
        app.state.ids = itertools.count()
        task = asyncio.create_task(worker(engine, app.state.pending))
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    app = FastAPI(lifespan = lifespan)

    @app.post("/generate")
    async def generate(body: GenerateBody):
        query = Request(next(app.state.ids), body.prompt)
        future = asyncio.get_running_loop().create_future()
        await app.state.pending.put((query, future))
        try:
            r = await future
        except Exception as e:
            raise HTTPException(status_code = 500, detail = "generation failed") from e
        return {
            "rid": r.rid,
            "output_text": r.output_text,
            "spec": r.spec,
            "rate": None if r.rate is None else float(r.rate),
            "reason": r.reason,
        }

    return app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default = "config.yaml")
    ap.add_argument("--port", type = int, default = 8000)
    a = ap.parse_args()
    cfg = Config.load(a.config)
    uvicorn.run(create_app(cfg), host = "127.0.0.1", port = a.port)

if __name__ == "__main__":
    main()


