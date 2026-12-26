# Inferix

A lightweight LLM inference engine designed to optimize latency, throughput, and memory usage under concurrent workloads.

Inferix combines adaptive scheduling, continuous batching, and KV-cache management with modular execution backends. Initial development targets Apple Silicon, with CPU and NVIDIA CUDA support planned.

**Status:** Early development. The architecture and roadmap are defined; implementation has not started.

## Planned Features

- Continuous batching to admit new requests as active requests finish.
- Priority-based scheduling with memory-aware admission control.
- KV-cache allocation, eviction, and prefix reuse.
- Dynamic token budgets and latency-aware scheduling.
- OpenAI-compatible endpoints with streaming responses.
- Metrics for latency, throughput, queue time, and memory usage.

## Architecture

```text
Clients / OpenAI-compatible API
               |
         Request Queue
               |
      Adaptive Scheduler
               |
       Execution Engine <-> KV-Cache Manager
               |
       Backend Abstraction
          /          \
     MLX / Metal    PyTorch
                   CPU / CUDA
```

Requests enter a queue with their priority, arrival time, and token limits. The scheduler selects batches based on available memory and the current workload.

The execution engine processes prompts during prefill, then generates tokens through successive decoding steps. The cache manager retains attention state and manages its allocation and reuse. Continuous batching allows completed requests to leave and queued requests to enter between execution steps.

## Technology Stack

| Component | Technology |
| --- | --- |
| Core runtime | Python |
| Model execution | MLX / PyTorch |
| GPU acceleration | Metal initially, CUDA later |
| API server | FastAPI |
| Concurrency | AsyncIO |
| Monitoring | Prometheus / Grafana |
| Testing | Pytest |
| Benchmarking | Custom load generator |
| Low-level optimization | C++, planned |

## Roadmap

- [ ] Core runtime: model loading, tokenization, prefill, decoding, and sequential inference.
- [ ] Scheduling: request queues, static batching, continuous batching, and priorities.
- [ ] Memory management: KV-cache allocation, prefix caching, and admission control.
- [ ] Adaptive serving: dynamic token budgets, latency-aware scheduling, and API endpoints.
- [ ] Benchmarking: TTFT, TPOT, tokens per second, peak memory, and P50/P95/P99 latency.
- [ ] Advanced optimization: hardware-specific execution, speculative decoding, and multi-model serving.

## License

[MIT](LICENSE)
