# Prefix-Cached Multi-Turn Chat Serving

December 2026.

## Introduction

Modern inference pipelines stay compute-bound by maintaining a dedicated cache over keys and values of prompts. This is beneficial as it prevents recomputation and only new tokens need to be processed. The same idea is extended to histories of multi-turn chat conversations. Instead of repeating decoding over entire past turns, one can prefill keys and values of past turns from a _prefix_ cache. This way, tokens for only the current turn are decoded. While this is feasible, the cache design is bottlenecked by memory size. Cache memory grows linearly with the length of the sequence as each new prefix is added to the cache. We circumvent this by implementing a Least Recently Used (LRU) cache. An LRU cache evicts entries that have the fewest hits and the most time spent in the cache.

We design and implement the prefix cache using the LRU eviction strategy. As before, we first develop the structure of the code base and then implement the main cache using hashing.

* Config - This is a standard config file that stores model and cache parameters. The `Config object acts as the main parameter store, which is passed to other modules.
* Model - We implement the decoder-only transformer from Vaswani et al. with a pre-normalization scheme. All modules are implemented from scratch.
* Common - A common utility file that stores `KVCache` and `Request` objects which structure the handling of keys and values.
* Engine - Our main inference engine that receives user inputs, manages the cache, prefills keys and values, decodes tokens and yields user outputs.
* Main - The main entry point that calls our engine over chat turns.

The full inference engine is available [here](https://github.com/karush17/inference-engines/tree/main/prefix_cache).

## Class and Model Setup

We begin by setting up common modules and the transformer model. Common modules consist of `Request` and `KVCache` objects. A `Request` contains sequence-level data which is used during prefill and decode. The object is handed to the main generation function and tokens are collected by greedily sampling from model logits. The `KVCache` object stores key and value projections collected following prefill and decode. It is the central object that is stored in the cache. For each text prefix, the cache maps its token IDs to a `KVCache` object. Metadata such as reference counts and creation times are also stored, as these are later used by the LRU eviction policy.

The model architecture consists of decoder-only transformer layers. We follow the architecture of Vaswani et al., consisting of an embedding layer, followed by sequential transformer blocks and the language modeling head. Each transformer block consists of layer normalization, causal multi-head self-attention, a residual connection from the input, layer normalization, a feedforward MLP with a ReLU nonlinearity and a residual connection from the attention output. The multi-head attention module is compatible with the prefill and decode stages, wherein cached keys and values are used during the projection stage. Each block returns its processed output and updated keys and values. Updated projections are stacked and stored in the cache.


## Caching System Prompts and Chat Histories

At the core of prefix caching is hashing keys and values against their token IDs. We create separate hashes for system prompts and chat histories. Our main motivation for this decision is that system hashes, unlike private user histories, can be saved to disk and used across conversations.

Each of the two hashes is a mapping from token IDs to tuples of `(keys, values)` tensors. Processing a request via the cache involves three steps.
* `check_cache` - Retrieve keys and values for the longest matching prefix, if they exist.
* `update_cache` - Store updated keys and values for the generated prefix/token.
* `evict_from_cache` - Execute the LRU eviction policy on cache.

### `check_cache`

The cache is checked upon receiving a turn request from the user. System prompt tokens and past-turn tokens are together passed to the check function. The function checks both caches by searching for the longest matching prefix. If such a prefix exists, the function increases its reference count, updates its hit timestamp, and returns the keys and values.

### `update_cache`

Following one step of token generation, updated keys, values and token IDs are passed to the update function. The function checks if the token ID sequence is not present in the hash. If that is the case, then a new `KVCache` object is created, storing copies of the keys and values, and added to the cache.

### `evict_from_cache`

The eviction function implements the LRU policy. Both caches are iterated over and their token ID sequences are filtered for unused items, i.e.- all items with reference counts of 0. From this smaller set, the function removes the one that were created the earliest. Removals are not atomic. We let the cache grow over its set threshold and compute the number of excess elements. These excess elements are removed when the cache is updated, i.e.- eviction takes place after every call to `update_cache`.


## Future Steps


Various improvements are possible for our current implementation. We discuss a few of these design decisions are listed below.

* The cache is restricted to one conversation and one specific user. Larger caches can extend to chat histories across users, workplaces, or enterprise groups. This would require scaling the cache across replicas and hosting a distributed and hierarchical cache. The hierarchy of the cache will further allow reuse of keys and values only in selected conversations.
* The cache maintains two separate hashes, one for system prompts and the other for chat histories. Since system prompts are prefixes to every chat history, a common hash may be utilized. Keys and values of system prompts can be marked by a `safe` flag, shielding them from eviction.
* Our prefix matching strategy checks for exact prefix hits. However, two cache items may be similar in prefix but have different reference counts and creation timestamps. This adds redundant memory that may be freed early to accommodate other items. An additional similarity-based policy can be utilized to minimize similar items in the cache. For instance, a prefix item with a high cosine similarity or high word overlap can be denied admission.
* Our model is a toy transformer with greedy decoding. A more natural choice would be to implement a larger transformer with top-k sampling or beam search decoding.



