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


## Features to add
* returning metrics in request
* batched queue
* asynced engine
* generation with spec off

