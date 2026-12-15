# Prefix-Cached Multi-Turn Chat Serving

December 2026.

## Introduction

Modern inference pipelines stay compute bound by maintaining a dedicated cache over keys and values of prompts. This is beneficial as it prevents recomputation and only new tokens need to be processed. The same idea is extended to histories of multi-turn chat conversations. Instead of repeating decoding over entire past turns, one can prefill keys and values of past turns from a _prefix_ cache. This way, tokens for only the current turn are decoded. While this is feasible, the cache design is bottlenecked by memory size. Cache memory grows linearly with the length of the sequence as each new prefix is added to the cache. We circumvent this by implementing a Least Recently Used (LRU) cache. An LRU cache evicts entries which have least hits and most time spent in the cache.

We design and implement the prefix cache using the LRU eviction strategy. As before, we first develop the structure of the code base and then implement the main cache using hasing.

* Config - This is a standard config file that stores model and cache parameters. Config object acts as the main parameter store which is passed to other modules.
* Model - We implement the decoder-only transformer from Vaswani et al with a pre-normalization scheme. All modules are implemented from scratch.
* Common - A common utility file that stores `KVCache` and `Request` objects which structure the handling of keys and values.
* Engine - Our main inference engine that receives user inputs, manages the cache, prefills keys and values, decodes tokens and yields user outputs.
* Main - The main entry point that calls our engines over chat turns.

The full inference engine is avaiable [here](https://github.com/karush17/inference-engines/tree/main/prefix_cache).

## Class and Model Setup


## Caching System Prompts



## Caching Chat Histories



## Future Steps


Various improvements exist for our current implementation. We discuss a few of those design decisions below.

* The cache is restricted to one conversation and one specific user. Larger caches can extend to chat histories across users, workplaces, or enterprise groups. This would require scaling the cache across replicas and hosting a distributed and hierarchical cache. The hierarchy of the cache will further allow reuse of keys and values only to selected conversations.
* The cache maintains two separate hashes, one for system prompts and the other for chat histories. Since system prompts are prefixes to every chat history, a common hash may be utilized. Keys and values of system prompts can be marked by a `safe` flag shielding them from eviction.
* Our prefix matching strategy checks for exact prefix hits. However, two cache items may be similar in prefix but present different reference hits and creation timestamps. This adds redundant memory which may be freed early to accomodate other items. An additional similarity-based policy can be utilized to minimize similar items in the cache. For instance, a prefix item with a high cosine similarity or high word overlap can be denied admission.
* Our model is a toy transformer with greedy decoding. A more natural choice will be to implement a larer parameter transformer with top-k sampling or beam search decoding.



