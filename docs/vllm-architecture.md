# vLLM 项目架构总结

vLLM 是一个高性能、易用的 LLM 推理与 serving 库（论文：PagedAttention, SOSP 2023）。

## 一、项目定位

vLLM 的核心目标是「高吞吐、低成本的 LLM 推理服务」，关键特性包括：

- **PagedAttention**：把 KV cache 按「块」分页管理，大幅减少显存碎片
- **Continuous batching**（连续批处理）+ chunked prefill + prefix caching
- 支持 200+ 模型架构、多种量化、投机解码、多模态、结构化输出、多种硬件（NVIDIA/AMD/Intel GPU、TPU、NPU 等）

## 二、技术栈分层

| 层 | 目录 | 职责 |
|---|---|---|
| Python | `vllm/` | 主体逻辑：调度、引擎、模型执行、API |
| C++/CUDA | `csrc/` | 性能关键 kernel：attention、MoE、量化、sampler、量化 KV cache 等 |
| Rust | `rust/` | 实验性的原生前端（`vllm-server`），通过 ZMQ+MessagePack 复用 Python 引擎核心 |
| Triton | `vllm/triton_utils/`、kernel 内嵌 | 部分算子用 Triton 自动生成 |

`csrc/` 里还有独立的 `AGENTS.md`，强调 `.cu` 文件按「实例化轴」（head size、dtype、block size）拆分以控制编译并行度。

## 三、核心引擎（V1 架构）

这是当前的主力架构，集中在 `vllm/v1/`。请求的完整生命周期：

```
HTTP/gRPC → entrypoints (OpenAI/Anthropic API)
   → AsyncLLM / LLM（高层入口）
   → LLMEngine（legacy 兼容层）
   → InputProcessor（tokenize、多模态预处理）
   → EngineCoreClient ──ZMQ/msgpack──▶ EngineCore（core.py）
        → Scheduler（连续批处理、KV 块分配）
        → Executor（单进程/多进程/Ray）
        → Worker → ModelRunner（真正的前向计算，GPU）
   → OutputProcessor（detokenize）→ 流式返回
```

### 关键目录职责（`vllm/v1/`）

- **`engine/`**：引擎核心与控制面
  - `core.py` — `EngineCore`，主循环（busy loop → step），持有 scheduler 和 KV cache
  - `core_client.py` — 前端与 EngineCore 之间的客户端（ZMQ + MessagePack，支持 in-process / multiprocess 两种模式）
  - `llm_engine.py` / `async_llm.py` — 高层 API
  - `input_processor.py` / `output_processor.py` / `detokenizer.py` — 输入预处理、输出后处理与解码
  - `admission_control.py`、`coordinator.py`（数据并行协调）、`parallel_sampling.py`

- **`core/`**：调度与 KV cache 管理
  - `sched/scheduler.py`（同步）、`async_scheduler.py`（异步 overlap）、`diffusion_scheduler.py`、`prefix_lm_scheduler.py`
  - KV cache 管理：`block_pool.py`、`kv_cache_manager.py`、`single_type_kv_cache_manager.py`、`kv_cache_coordinator.py`、`kv_cache_planning.py`

- **`worker/`**：实际执行
  - `worker_base.py`、`gpu_worker.py`、`cpu_worker.py`、`xpu_worker.py`
  - `gpu/model_runner.py` — **最核心的前向路径**（AGENTS.md 列为最高优先级核心文件）
  - `gpu/input_batch.py`、`block_table.py`、`sample/`、`cudagraph_utils.py` 等

- **`executor/`**：分布式执行
  - `uniproc_executor.py`（单进程）、`multiproc_executor.py`（多进程）、`ray_executor_v2.py`（Ray 分布式）

- **`attention/`**：注意力后端抽象与选择（FlashAttention、FlashInfer 等）

## 四、其他重要子系统

- **`model_executor/`**：`models/`（200+ 模型架构）、`layers/`、`model_loader/`（权重加载与分片）、量化
- **`distributed/`**：张量/流水线/数据/专家/上下文并行（`parallel_state.py`）、custom all-reduce、**KV 传输**（`kv_transfer/`，用于 disaggregated prefill/decode）、EPLB 专家并行负载均衡
- **`vllm/v1/spec_decode/`**：投机解码（EAGLE、n-gram 等）
- **`vllm/v1/structured_output/`**：结构化输出（xgrammar/guidance）
- **`vllm/multimodal/`**：多模态输入处理
- **`vllm/lora/`**：多 LoRA 支持
- **`vllm/entrypoints/`**：OpenAI、Anthropic、gRPC、CLI、MCP 等前端
- **`rust/`**：原生 Rust 前端，按 crate 分层（`vllm-server` → `vllm-chat`/`vllm-text` → `vllm-engine-core-client`），依赖方向严格向下

## 五、设计要点（来自 AGENTS.md）

vLLM 对**核心文件**有严格约束（`v1/engine/core.py`、`v1/core/sched/scheduler.py`、`v1/worker/gpu/model_runner.py` 等），要求：非默认功能不侵入核心路径；稳态执行路径禁止引入 CPU/GPU 同步；改动最小化、寻找统一抽象。
