## 3. Speculative decoding server

Scenario. Interactive latency is dominated by decode steps. Add speculative decoding to cut per-token latency without changing the output distribution, and make it adaptive under load.

## Model

A target/draft pair from the same family (for example Qwen2.5-1.5B with Qwen2.5-0.5B).

## Pipeline stages

1. Draft generation. Run the draft model for k tokens autoregressively with its own KV cache.
2. Verification. Run one target forward pass over the k draft tokens, then apply the accept/reject rule with residual resampling.
3. Batching. Support a batch where sequences accept different numbers of tokens.
4. Adaptive k. Adjust k per request from recent acceptance rates, and turn speculation off when the batch is large (compute-bound).

## Requirements

* The speculation on/off decision is logged with the reason.

## Week plan

* Day 1: Draft and target generation loops with separate caches.
* Day 2: Verification with residual resampling; distribution test.
* Day 3: Batched speculation with ragged acceptance.
* Day 4: Adaptive k and load-aware disabling.
* Day 5: write-up.


## Usage

1. Run synchronously with toy requests.

```
python main.py --config=config.yaml
```

2. Run asynchronously.

Buld and launch the app.

```
python runner.py --config=config.yaml
```

Then send requests one at a time.

```
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, how are you?"}'
```

Test batch processing and speculation mode off (in compute-bound setting) with parallel requests.

```
seq 1 32 | xargs -P 32 -I{} curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Tell me a fact about the number {}"}' \
  -w '\n'
```

