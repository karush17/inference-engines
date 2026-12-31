
## Inference Engines

This repository is a collection of inference infrastructure projects implemented from scratch. Inference engines include a mix of design decisions and patterns. Implementations are kept faithful to production-level aspects. Each engine is accompanied by a writeup.

Note - AI Assistance was used for projects.

## Usage

Each directory consists of an inference engine. Engine description is included in README.md. Datasets are downloaded and processed in the data directory. writeup.md includes system design, documentation and explanation of choices.

Run the engine on fixed data. Each pipeline has several isolated stages, main entry point is runner.py. Refer to each engines's README.md for instructions.

```
python runner.py
```

Throughput profiling is carried out using py-spy. Each component may be profiled separately.

```
sudo py-spy record -o record_runner.svg -- python runner.py
```

## Engines

Below is the complete list of engines implemented.

|S. No.|Engine|Description|Writeup|
|:----:|:------:|:---------:|:-----:|
|1.|Minimal Paged Attention|Paged KV cache for Qwen 2.5 wit async serving.|[(link)](minimal_inference/writeup.md)|
|2.|Prefix-Cached Multi-Turn Chat Serving|LRU Prefix Cache with stored keys and values of chat history.|[(link)](prefix_cache/writeup.md)|
|3.|Speculative Decoding Server|Batched speculative decoding served a producer-consumer queue-based app.|[(link)](spec_decoding/writeup.md)|





