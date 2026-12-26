# Inferix

## Adaptive LLM Inference Engine

Inferix is a planned lightweight inference engine for serving large language models under concurrent workloads. Its goal is to explore how scheduling, batching, and memory management affect latency, aggregate throughput, and memory consumption.

The project is a learning exercise in inference systems engineering, inspired by the problems addressed by runtimes such as vLLM and SGLang. Development will begin with a clear sequential baseline and introduce optimizations one at a time, with measurements and explanations for each change.

**Current status: design and learning phase.** This repository contains project documentation and an MIT license. The engine, API, backends, benchmarks, and directory structure described below are proposals. No serving features or performance results are implemented yet.

## Project goals

- Understand the full path from a text prompt to streamed output tokens.
- Build a manual autoregressive generation loop using pretrained models.
- Serve concurrent requests through explicit queues and scheduling policies.
- Compare sequential execution, static batching, and continuous batching.
- Manage the lifecycle and memory footprint of the attention key-value cache.
- Adapt scheduling decisions to queue pressure, latency, and available memory.
- Expose a documented subset of an OpenAI-compatible API.
- Measure improvements against reproducible baselines.

Initial development is intended for an Apple Silicon Mac. A modular execution backend will leave room for CPU support and later NVIDIA CUDA support. The exact model, dependency versions, and supported hardware will be selected and documented when implementation begins.

## Why inference needs an engine

A pretrained model supplies the computation that predicts the next token. Serving that model also requires decisions about which requests execute, how much work each iteration performs, where intermediate state lives, and what happens when capacity is exhausted.

Requests arrive at different times and have different prompt lengths and output limits. A long request can hold up shorter requests. A fixed batch can lose utilization as its members finish. Retaining attention state saves repeated computation but consumes memory as sequences grow.

Inferix will make these tradeoffs explicit. Higher aggregate throughput can come at the cost of longer waits for individual requests, and lower memory use can require recomputation. The objective is to understand and measure these tradeoffs rather than assume every optimization improves every metric.

## Proposed architecture

```text
Client applications / OpenAI-compatible API
                     |
                     v
              Request validation
                     |
                     v
                Request queue
         Priority | Arrival time | Limits
                     |
                     v
             Adaptive scheduler <------ Observability
          Batching | Admission | Preemption      ^
                |             |                 |
                v             v                 |
        Execution engine <-> Memory manager ----+
        Prefill | Decode     KV-cache allocation,
        Sampling | Output    eviction, and reuse
                |
                v
         Backend abstraction
        /          |          \
 Apple Silicon    CPU      NVIDIA CUDA
 MLX / Metal    PyTorch    PyTorch, later
```

The scheduler decides what should run. The execution engine advances the selected requests. The memory manager tracks cache ownership and capacity. Backends perform model computation using the capabilities supported by their framework and hardware.

### Request queue and lifecycle

Each request is expected to carry an identifier, prompt tokens, arrival time, priority, generation settings, output token limit, and cancellation state. Its generated tokens, timing measurements, and cache ownership must remain associated with that request throughout execution.

The proposed lifecycle is:

```text
Received -> Validated -> Queued -> Prefill -> Decode -> Completed
                           ^                    |
                           +------ Paused <-----+

Any live state -> Cancelled or Failed -> Resource cleanup
```

The pause and resume path is a later capability. Completion, cancellation, and failure must release request resources. A queue will need a capacity limit and an explicit overload response so that excess traffic cannot grow memory use indefinitely.

### Adaptive scheduler

The scheduler will choose work at iteration boundaries using request priority, waiting time, token budgets, and memory availability.

- **Admission control:** decide whether a waiting request can start safely while leaving room for active requests to grow.
- **Batch selection:** choose compatible requests for the next execution step.
- **Priority and fairness:** allow priority preferences while using aging or another documented policy to limit starvation.
- **Iteration token budget:** bound the amount of prompt and decode work submitted in one step.
- **Preemption:** pause selected requests when necessary, with an explicit strategy for retaining or reconstructing their cache.

Here, adaptive means policy decisions respond to measured system conditions. A learned scheduling model is not required. Early policies should be simple enough to explain and compare with first-come, first-served scheduling.

An iteration budget controls when work executes. It should not silently shorten a user's requested maximum output length. Queue pressure and memory estimates will be treated as inputs to scheduling, not permission to change generation semantics.

### Execution engine

The execution engine will coordinate model loading, tokenization, prefill, decoding, sampling, and output delivery.

**Tokenization** converts text into token IDs using the tokenizer associated with the model. Chat templates, special tokens, padding, and positional information affect correctness and must be handled consistently.

**Prefill** processes the prompt and creates the initial attention cache. Causal masking preserves token order even when many prompt positions are computed together. The logits at the final prompt position can be used to sample the first generated token.

**Decoding** repeatedly feeds the next token into the model, updates the cache, and samples another token. For a conventional generation loop, each active request produces one token per decode iteration until it reaches an end-of-sequence token, output limit, or another supported stopping condition.

**Sampling** converts model logits into a token choice. The baseline should begin with greedy selection. Temperature, top-k, top-p, and reproducible random sampling can follow after correctness is established.

**Output delivery** returns completed text or streams incremental output. Token boundaries do not always align with complete text characters, so streaming must use appropriate incremental decoding.

### Backend abstraction

A common backend interface is intended to cover model loading, prefill, decode steps, cache operations, capability reporting, and device memory measurements where available.

MLX is the intended starting point for Apple Silicon exploration. PyTorch offers another path for CPU execution and device-specific backends such as MPS and CUDA. MPS is PyTorch's Apple GPU backend; it is distinct from MLX. Backend capabilities and performance must be checked separately.

The interface must not imply that all devices support identical kernels, cache layouts, or batching strategies. A scheduler cannot achieve true batched execution merely by collecting requests: the backend must execute a batch and maintain the correct per-request masks, positions, and cache state.

Low-level C++ or device-specific kernels are later options after profiling identifies a concrete bottleneck.

## Batching strategies

### Sequential baseline

One request completes before the next begins. This is the reference implementation for generation correctness and a baseline for performance comparisons.

### Static batching

Several requests start together in a fixed batch. Unequal sequence lengths require masking and potentially padding. Finished slots can sit unused while longer requests continue, depending on the implementation.

### Continuous batching

Batch membership changes between iterations. Finished requests leave, and queued requests can enter without waiting for every existing member to finish.

For example, if A finishes while B still has tokens to generate, C can be admitted into the freed capacity. C still needs prefill before its decode work can join B's. Efficiently coordinating those stages requires backend support and careful cache bookkeeping.

Long prefills can delay decode steps for existing requests. Chunked prefill, which divides a prompt into bounded pieces, is a later scheduling technique to investigate if measurements show this problem.

AsyncIO will help coordinate clients, queues, cancellation, and streaming. It does not automatically combine model calls into a batch or make blocking model computation concurrent. The runtime will need an explicit model execution owner and a way to avoid blocking the API event loop.

## Memory management

### What the KV cache stores

Transformer attention produces key and value tensors for previously processed tokens. Retaining these tensors avoids recomputing the historical keys and values at every generation step. The cache grows with the number of cached tokens and active requests; attention still needs to read relevant history.

For a conventional decoder with uniform layer geometry and a full KV cache, a useful estimate is:

```text
KV bytes approximately =
    2
    * number_of_layers
    * number_of_cached_tokens_across_requests
    * number_of_KV_heads
    * head_dimension
    * bytes_per_element
```

The factor of two represents keys and values. Use the number of KV heads, which can differ from query heads in grouped-query or multi-query attention. This estimate excludes allocator overhead, padding, metadata, temporary tensors, and architecture-specific cache behavior.

Model weights, cache tensors, and temporary execution buffers all contribute to memory use. Quantizing weights does not automatically quantize the cache. On Apple Silicon, CPU and GPU share physical memory, so memory pressure must be assessed across the system.

### Planned cache manager

The cache manager will track which request owns each allocation, how much capacity remains, and when memory can be reused.

1. Begin with a straightforward per-request cache lifecycle.
2. Introduce fixed-size blocks and logical-to-physical block mappings.
3. Track shared block references and protect shared prefixes from in-place mutation.
4. Evict reusable, inactive cache entries when capacity is needed.
5. Connect allocation estimates and actual usage to admission control.

A block allocator alone is not a PagedAttention implementation. The model's attention path must consume the proposed cache layout for physical paging to provide the intended execution benefits. If a backend only supports contiguous cache tensors, that limitation must be documented and measured.

### Prefix caching

Requests with the same token prefix may be able to reuse its computed attention state. Reuse requires matching model identity and revision, token IDs, positions, cache format, and other computation-affecting settings. Matching visible text alone is insufficient.

The design must distinguish reusable prefix state from cached final answers. Prefix caching still requires computation for the uncached suffix and generation. Cache sharing and isolation rules must be explicit before serving multiple users.

### Eviction and preemption

Evicting an unused prefix entry is different from discarding an active request's cache. An active request cannot resume correctly after losing its cache unless that state is restored or recomputed from its token history.

Initial memory pressure handling should prefer safe admission limits. More advanced preemption can later compare recomputation and offloading, including the latency and memory costs of each. Growth estimates need runtime checks and headroom because requested maximum lengths do not describe all temporary allocations.

## Proposed technology stack

| Component | Intended technology | Purpose |
| --- | --- | --- |
| Core engine | Python | Request lifecycle, scheduling, and orchestration |
| Initial model execution | MLX / PyTorch | Pretrained model execution and cache experimentation |
| Initial accelerator | Apple Metal through supported frameworks | Apple Silicon GPU execution |
| Later accelerator | NVIDIA CUDA | Backend expansion and hardware comparisons |
| Low-level optimization | C++ and device-specific kernels, when justified | Address measured execution bottlenecks |
| API | FastAPI | Validation, HTTP endpoints, and streaming |
| Concurrency | AsyncIO | Queues, client coordination, and cancellation |
| Monitoring | Prometheus and Grafana | Metrics collection and visualization |
| Testing | Pytest | Correctness, lifecycle, and scheduling checks |
| Benchmarking | Custom load generator | Controlled workloads and reproducible comparisons |

These are design choices, not installed dependencies or a support matrix. Versions and setup commands will be added after validating the first execution backend.

## Proposed API scope

The eventual API is intended to support a documented subset of OpenAI-compatible behavior, beginning with text generation and then chat formatting where supported by the selected model.

Candidate routes include `POST /v1/completions`, `POST /v1/chat/completions`, `GET /v1/models`, and separate health and metrics endpoints. None exists yet.

Compatibility requires specifying supported request fields, response shapes, token usage, finish reasons, errors, and streaming behavior. Chat completion also requires the correct model-specific chat template. Endpoints will not imply support for tools, multimodal inputs, or every OpenAI API feature.

Slow or disconnected clients must not retain unlimited buffered output or cache allocations. Backpressure, cancellation, overload responses, and cleanup are part of the serving design.

## Observability and benchmarking

### Metrics and definitions

| Metric | Planned interpretation |
| --- | --- |
| Time to first token (TTFT) | Time from request submission to receipt of the first generated token at the client |
| Time per output token (TPOT) | For outputs of at least two tokens, `(last token time - first token time) / (output tokens - 1)` |
| Inter-token latency | Distribution of intervals between consecutive generated tokens |
| Aggregate throughput | Total generated output tokens across requests divided by the measured wall-clock interval |
| Request throughput | Completed requests per second, with errors reported separately |
| Queue latency | Time from queue entry to first scheduled execution |
| End-to-end latency | Time from submission to completed response |
| Memory | Peak process and device allocation measurements, with their measurement methods recorded |
| Cache behavior | Active blocks, free capacity, reuse hits, evictions, and preemption counts |

Client TTFT includes networking, queueing, tokenization, prefill, sampling, and delivery. Internal stage timings should be reported separately to identify bottlenecks. Non-streaming responses cannot directly expose client token arrival times, so streaming measurements or clearly labeled server timings are needed.

P50, P95, and P99 describe the median and tail of a distribution. Reports should state which metric they summarize, sample counts, and how timeouts, cancellations, and failed requests were handled. Single-token responses have no post-first-token interval and should be excluded from TPOT calculations with their count recorded.

### Benchmark methodology

- Keep the model revision, tokenizer, backend, precision, sampling settings, and token lengths consistent across comparisons.
- Record hardware, available memory, software versions, power conditions, and repository commit.
- Separate model loading and warm-up from steady-state measurements.
- Sweep concurrency and request arrival rates across short, long, and mixed workloads.
- Include both fixed-concurrency clients and independently scheduled arrivals to reveal queue buildup.
- Compare sequential, static-batch, continuous-batch, and adaptive policies on the same workload.
- Report generated token counts and completion rates alongside throughput so early exits cannot masquerade as gains.
- Separate cold-prefix and warm-prefix tests and document cache resets.
- Account for lazy evaluation and asynchronous device execution before trusting timings.
- Repeat runs and report variability, memory pressure, errors, and tail latency.

The sequential baseline may queue concurrent arrivals while executing one request at a time. It should use the same offered workload and measurement boundaries as the optimized engine. Memory savings must identify whether they concern cache allocation or total peak memory; increased concurrency can increase total memory even when allocation is more efficient.

### Stretch objectives

| Metric | Target relative to the sequential baseline |
| --- | --- |
| Aggregate output token throughput | 2-4x under concurrent workloads |
| TTFT under load | 30% reduction |
| Peak memory consumption | 20-30% reduction under a defined comparable workload |
| Concurrent requests | 32 or more, depending on hardware and workload |
| Latency percentiles | Document P50, P95, and P99 |

These are experimental stretch targets, not achieved results or guarantees. Some targets may conflict, and feasible concurrency depends on model size, context lengths, cache representation, and available memory. There are no benchmark results yet.

## Development roadmap

The schedule below describes implementation stages after the prerequisite study. The week numbers are estimates, not deadlines.

| Stage | Focus | Planned work | Evidence required before progressing |
| --- | --- | --- | --- |
| Week 1 | Core inference runtime | Model and tokenizer loading, manual generation, prefill, decoding, sequential baseline | Correct deterministic generation and documented baseline timings |
| Week 2 | Scheduling and concurrency | Request queue, static batching, continuous batching, priority policies | Concurrent request isolation, fairness checks, and measured batching behavior |
| Week 3 | Memory optimization | Cache lifecycle, block allocation, prefix reuse, memory-aware admission | Allocation accounting, cleanup, prefix validity, and measured memory behavior |
| Week 4 | Adaptive policies and serving | Dynamic iteration budgets, latency-aware scheduling, API subset, load tests | Streaming and cancellation checks plus comparable latency and throughput reports |
| Weeks 5-6 | Advanced experiments | Hardware-specific optimization, speculative decoding, multi-model serving, external comparisons | Profiling evidence and controlled comparisons for each experiment |

Speculative decoding uses a draft model to propose tokens and a target model to verify them. Its benefit depends on acceptance rates and verification cost; preserving the target distribution requires a correct acceptance procedure. Multi-model serving adds model residency and memory scheduling problems. Both are advanced experiments after the single-model runtime is understood.

Comparisons with existing engines will only be made on supported hardware and comparable configurations. Results from different devices will be labeled rather than treated as direct engine speed comparisons.

## Proposed repository structure

Only `README.md` and `LICENSE` currently exist. The following layout is a proposal for future implementation:

```text
Inferix/
├── engine/
│   ├── runtime.py         # Runtime lifecycle and orchestration
│   ├── scheduler.py       # Queue policies and batch selection
│   ├── executor.py        # Prefill and decode coordination
│   ├── tokenizer.py       # Tokenization and incremental decoding
│   ├── request.py         # Request state and generation settings
│   └── sampler.py         # Token selection
├── memory/
│   ├── allocator.py       # Block allocation and accounting
│   ├── kv_cache.py        # Cache ownership and prefix reuse
│   └── eviction.py        # Eviction policies
├── backends/
│   ├── base.py            # Backend contract and capabilities
│   ├── mlx_backend.py     # Intended Apple Silicon backend
│   └── torch_backend.py   # Intended PyTorch backend
├── api/                  # HTTP schemas, routes, and streaming
├── benchmarks/           # Load generation and experiment reports
├── monitoring/           # Metrics and dashboard configuration
├── tests/                # Correctness and integration checks
├── docs/                 # Design notes and learning material
├── README.md
└── LICENSE
```

## Learning path before implementation

Study the foundations in this order. The checkpoints are understanding goals; implementation will begin after the learning phase.

| Order | Topic | What to understand | Readiness checkpoint |
| --- | --- | --- | --- |
| 1 | Python and tensor fundamentals | Classes, dataclasses, generators, shapes, broadcasting, matrix multiplication, dtypes | Trace tensor shapes through a small attention calculation |
| 2 | Decoder-only transformers | Embeddings, causal attention, Q/K/V, positional information, residual layers, logits | Explain how prompt tokens become next-token logits |
| 3 | Tokenization and generation | Token IDs, special tokens, chat templates, greedy selection, temperature, top-k, top-p, stopping | Walk through several autoregressive steps on paper |
| 4 | Prefill, decoding, and KV caching | Cached state, cache growth, attention over history, multi-query and grouped-query attention | Explain what caching saves and estimate its memory cost |
| 5 | Hardware and execution | CPU versus GPU, bandwidth versus compute, unified memory, precision, quantization, lazy evaluation | Explain why decode and prefill can have different bottlenecks |
| 6 | Python concurrency | Event loops, tasks, queues, cancellation, backpressure, blocking work | Explain why async request handlers alone do not produce batched GPU execution |
| 7 | Scheduling and batching | FIFO, priorities, aging, admission control, static and continuous batches, token budgets | Trace a schedule for requests with unequal prompt and output lengths |
| 8 | Memory systems | Allocation, fragmentation, blocks, reference counting, copy-on-write, eviction | Explain when a shared cache block can safely be reused or released |
| 9 | Serving interfaces | HTTP, JSON schemas, FastAPI, streaming events, timeouts, disconnects | Describe the full lifecycle of a streamed request that is cancelled |
| 10 | Measurement and testing | TTFT, TPOT, throughput, percentiles, warm-up, synchronized timing, deterministic references | Design a fair comparison between sequential and batched execution |

Prioritize topics 1-5 before the first runtime stage. Learn the remaining topics before their corresponding development stages. Advanced C++, custom kernels, CUDA programming, speculative decoding, and distributed serving can wait until profiling and project scope justify them.

### Starting references

- [Hugging Face: how KV caching works](https://huggingface.co/docs/transformers/main/en/cache_explanation) for attention-state reuse and cache growth.
- [MLX documentation](https://ml-explore.github.io/mlx/build/html/index.html) for array execution, lazy evaluation, unified memory, and Apple Silicon examples.
- [PyTorch MPS backend documentation](https://docs.pytorch.org/docs/stable/notes/mps.html) for PyTorch execution on Apple GPUs.
- [Python AsyncIO documentation](https://docs.python.org/3/library/asyncio.html) for tasks, queues, and cooperative concurrency.
- [FastAPI documentation](https://fastapi.tiangolo.com/) for API validation and serving fundamentals.
- [Prometheus metric types](https://prometheus.io/docs/concepts/metric_types/) for counters, gauges, and latency distributions.
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) for the motivation and design behind paged KV-cache management. Read after the attention and cache foundations.

## Getting started

The repository can be cloned for reading and planning:

```bash
git clone https://github.com/ownncarr/Inferix.git
cd Inferix
```

There is no installation procedure, dependency manifest, model download, server command, or test suite yet. These will be documented when the first runtime is implemented. The immediate next step is to study token generation, attention, prefill, decoding, and cache behavior before writing the engine.

## License

Inferix is licensed under the [MIT License](LICENSE). Model weights, datasets, and third-party dependencies retain their own licenses and access requirements.
