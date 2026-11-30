## 1. Minimal LLM inference engine from scratch

Scenario. Your team wants to understand what vLLM and TensorRT-LLM actually do before choosing one. Build a minimal but real inference engine for a small decoder-only model.
Model. Qwen2.5-0.5B, Llama-3.2-1B or TinyLlama, with weights loaded from safetensors into your own model code.

## Pipeline stages

1. KV cache. Use a contiguous per-sequence cache first, with prefill and decode as separate code paths.
2. Paged KV cache. Replace the contiguous cache with a block allocator (free list, per-sequence block table), and gather KV blocks in attention.
3. Continuous batching. Run an iteration-level scheduler that admits new requests each step, evicts finished ones, and preempts (recomputes or swaps) when KV memory runs out.
4. Sampling. Batched temperature, top-k, top-p and repetition penalty with per-request parameters and seeds.
5. Detokenize and stream. Incremental detokenization that handles split UTF-8 characters, stop sequences without leaking partial matches, and SSE streaming.


## Requirements

* The KV allocator never leaks blocks (assert free-block count returns to the initial value after the load test).
* A cancelled request frees its KV blocks within one scheduler step.


## Week plan

* Day 1: Setup with HF.
* Day 2: Contiguous KV cache, prefill/decode split, batched sampling.
* Day 3: Paged KV allocator and block-table attention.
* Day 4: Continuous batching scheduler with preemption.
* Day 5: write-up.

## Usage

1. Generate requests.

```
python generate_requests.py
```

2. Configure model for inference once.

```
python configure.py
```

3. Run inference.

```
python runner.py
```

