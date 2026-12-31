# Speculative Decoding Server

January 2027.

## Introduction

Modern inference engines require accelerated decoding in order to serve multiple users. This presents a unique trade-off wherein the size of the model grows and increases token latency. Speculative Decoding (SD) is an efficient way of addressing this quality-efficiency trade-off. Instead of the larger model generating all the tokens, a smaller drafter model drafts the next $k$ tokens. The larger verifier model then accepts/rejects these $k$ tokens using rejection sampling over log probabilities of tokens. Accepted tokens are preserved. In the case of rejected tokens, the verifier model fills in its own token predictions. These are then added to the sequence.

Here we implement and a speculative decoding pipeline using the open-source Qwen 2.5 model series. We use the smaller 0.5B model as our draft model and the larger 1.5B model as the verifier model. Our inference pipeline consists of the main inference engine, which is wrapped in an app interface. The interface serves requests asynchronously. Further, we add the following key features to make serving efficient and fault-tolerant.
* Batching - User requests are batched to make forward passes compute-bound.
* Adaptive Speculation - In case token acceptance rates cross an `acceptance_threshold`, speculation is turned off to preserve quality.
* Producer-Consumer Architecture - Our queue-based producer-consumer architecture isolates the pre and post-processing stages and user requests are processed serially in FIFO order.

The full pipeline is available [here](https://github.com/karush17/inference-engines/tree/main/spec_decoding).

## Server Design

```text
HTTP Request (JSON) -> FastAPI App -> Producer Queue -> Preprocessing -> Model -> Postprocessing -> Consumer Queue -> Server display
```

The inference pipeline consists of separate pre and post-processing stages. Inputs are parsed as HTTP JSON requests sent over a `uvicorn` server. The `FastAPI` app fetches and passes the request to the main worker thread running the inference engine. The engine runs speculative decoding, logs metrics, and returns the completed request. The app routes the generated text back to the user via the server. We now discuss each stage of the inference pipeline in detail.

### Speculative Decoding

The speculative decoding stage forms the main operational logic of the pipeline. It is implemented in a `generate` function which takes batched prompts as inputs and returns the corresponding generated batched tokens. We begin by generating $k$ draft tokens using the draft model. Generated tokens and their probabilities $q$ (as `[b, k, d]` tensors) are passed to the verifier model. The verifier first yields its own probabilities $p$ for the draft tokens. Token acceptance is computed by checking $p < q$. In case a token at position $i$ is rejected, then all tokens following $i$ are also rejected. That is, we assess for causal acceptance.

Rejected token slots need to be filled in by the verifier's predicted tokens. Thus, we sample these predictions by first constructing the residual distribution $p_{next} - q_{next}$ and sampling positive entries. These tokens are then scattered to only those slots which are empty and precede an accepted token. Finally, output sequences are padded and lengths for each sequence are incremented by the number of slots that were completed. This process continues until all sequences have finished decoding, i.e.- all sequences have reached the `eos_token_id` or reached the `max_new_tokens` limit.

```python
    @torch.no_grad()
    def verify_draft_tokens(self, draft_tokens, draft_probs, teacher_probs):
        b, k, V = draft_probs.shape
        idx = draft_tokens[..., None]

        q = draft_probs.gather(-1, idx).squeeze(-1)
        p = teacher_probs[:, :k].gather(-1, idx).squeeze(-1)

        accepted = torch.rand_like(q) * q < p
        n_acc = accepted.long().cumprod(dim=1).sum(dim=1)

        q_pad = torch.cat([draft_probs, draft_probs.new_zeros(b, 1, V)], dim=1)
        pos = n_acc[:, None, None].expand(-1, 1, V)
        p_next = teacher_probs.gather(1, pos).squeeze(1)
        q_next = q_pad.gather(1, pos).squeeze(1)

        residual = (p_next - q_next).clamp_min(0)
        residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p_next)
        next_tok = torch.multinomial(residual, 1)

        out = torch.cat([draft_tokens, draft_tokens.new_zeros(b, 1)], dim=1)
        out.scatter_(1, n_acc[:, None], next_tok)

        num_valid = n_acc + 1
        mask = torch.arange(k + 1, device=out.device) < num_valid[:, None]
        return out.masked_fill(~mask, self.pad_token_id), num_valid
```

### Engine (Producer Side)

The inference engine is constructed using a producer-consumer queue-based architecture. The producer queue fetches `Request` objects from the app. If samples can be batched up to a `batch_size` then the queue is emptied and the engine starts decoding. Otherwise, the process waits for the queue to fill up for a finite time after which the queue is consumed. The queue continues to be checked every time a new request is added. The asynchronous design of the producer side allows us to both fetch requests and process them in a timely manner. This minimizes per-user latency and attempts to keep the decoding process compute-bound.

In case the queue size exceeds a certain `compute_bound_batch_size`, then speculation is turned off. Requests are batched and processed via the larger verifier model. This allows us to bypass speculation and better utilize model FLOPs. Similarly, in case the moving average statistic of the token acceptance rate falls below an `acceptance_threshold`, speculation is turned off.

### Engine (Consumer Side)

Once the decoding process is finished, generated tokens are detokenized and mapped back to their request objects via their request IDs. Along with their text, the speculation mode (ON/OFF) and its reason are also stored in the request object. Requests are then put in the consumer queue, which is consumed once the app calls `get_results`.

### Serving Interface

The serving interface is an asynchronous app that bridges between user requests and the inference engine. It consists of three functions which we discuss in detail below.

* `create_app` - This function creates a `FastAPI` app using a `lifespan` function via a uvicorn server. The lifespan is an asynchronous context manager which initializes the engine and producer and consumer queues, and runs the engine in a separate `worker` thread. Requests are parsed from JSON inputs to pydantic models and put into the producer queue via their futures.

The `lifespan` function is key here as it only runs twice, once at the beginning and once at the end of the app. It adds custom attributes such as a pending attribute, an `asyncio.Queue()` which is used to communicate with the worker thread. The pending queue is awaited and once the future is available with its result, it is returned as a JSON over the server.

```python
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
```

* `worker` - The worker process runs the inference engine and it is the main event loop. It fetches items from the pending async queue up until a fixed deadline. These items are then batched as requests and put in the producer queue via the `run_batch` function. Once each request is processed, its results are extracted and set into the future for that request item.

```python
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
```

* `run_batch` - This is a separate function performing handover from the worker thread. It collects items from the worker, puts them in the producer queue and consumes the consumer queue once it is ready.

## Future Steps

While our inference pipeline is asynchronous and thread-safe, several avenues exist for future improvement.
* We currently limit speculation modes to batched requests. However, future versions can consider turning speculation on or off per request.
* Our current setup does not check for retries and timeouts, which would make the pipeline fault-tolerant from the server side as well.
* We use toy open-source models whose generation quality and context lengths are limited. Future iterations can consider longer context lengths, which would require smaller batch sizes and additional worker threads.


