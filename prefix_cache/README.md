## 2. Prefix-cached multi-turn chat serving

Scenario. Your chat product sends a 2,000-token system prompt plus the full conversation history on every turn. Most compute is wasted re-prefilling the same tokens. Build prefix caching and cache-aware routing across replicas.

## Pipeline stages

1. Workload. Simulate multi-turn conversations with shared system prompts (5 different prompts across tenants) and growing histories.
2. Prefix cache. Hash KV blocks (or use a radix tree) keyed on token prefix; reuse matched blocks with reference counts.
3. Eviction. LRU over unreferenced blocks, with a policy that protects system-prompt blocks.
4. Copy-on-write. Two conversations diverging from a shared prefix must not corrupt each other's blocks.
5. Cache metrics. Report hit rate per tenant, prefill tokens saved, and memory held by the cache.


## Requirements

* Outputs with and without the cache are identical under greedy decoding.


## Week plan

* Day 1: Multi-turn workload generator; baseline measurements.
* Day 2: Block hashing or radix-tree prefix cache with reference counts.
* Day 3: Eviction policy, copy-on-write, correctness tests.
* Day 4: Cache metrics.
* Day 5: Writeup.

