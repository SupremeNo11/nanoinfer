# nanoinfer 分布式推理引擎 —— 架构设计

> 目标：构建一个可在**单机单卡 / 单机多卡 / 多机多卡**上运行的真实 LLM 推理引擎。
> 参考架构：vLLM V1（引擎核 + 可插拔执行器 + 分页 KV Cache + 分片权重加载）。

## 1. 已锁定决策

| 决策 | 选择 | 架构含义 |
|------|------|---------|
| 目标规模 | TP/PP/DP 全都要（面向大模型） | 完整分布式：分片加载、集合通信、流水线都在范围 |
| 分布式运行时 | torch.distributed + NCCL + 自写 launcher | 无重依赖（不引入 Ray），自己管进程组和启动 |
| 构建顺序 | DP 先行，TP/PP 可插拔后补 | 先单卡正确 → 再 DP 提吞吐 → 再 TP/PP 上大模型 |

> 验证策略：用 Qwen3-0.6B 做**正确性**验证（与 transformers 数值对齐），用**更大的模型**做 TP/PP 的规模化验证。

## 2. 目录结构

```
src/nanoinfer/
├── config.py                 # 配置层级：EngineConfig 聚合 Model/Cache/Scheduler/Parallel/Device/Load
│                             #          + SamplingParams（frozen dataclass，处处下传）
├── model/                    # 从零实现 Qwen3（可 TP/PP 分片）
│   ├── config.py             #   Qwen3Config
│   ├── norm.py               #   RMSNorm
│   ├── rope.py               #   RotaryEmbedding（RoPE）
│   ├── attention.py          #   GQA 注意力（支持 TP：KV 头按 rank 分片）
│   ├── mlp.py                #   SwiGLU（支持 TP：gate/up 列并行、down 行并行）
│   ├── layer.py              #   DecoderLayer
│   ├── model.py              #   Qwen3ForCausalLM（支持 PP：按层切 stage）
│   └── loader.py             #   safetensors → 分片加载（shard-at-init）
├── engine/                   # 引擎核（与拓扑无关）
│   ├── config.py             #   SchedulerConfig / CacheConfig
│   ├── sequence.py           #   Sequence / SequenceGroup / SequenceStatus / Request
│   ├── scheduler.py          #   token 预算调度 + waiting/running 队列 + FCFS/优先级 + 抢占
│   ├── kv_cache.py           #   分页 KV Cache 管理器（allocate_slots/free，TP 下按 KV 头分片）
│   ├── runner.py             #   ModelRunner：batch → 前向 → logits
│   ├── sampler.py            #   greedy / temperature / top-k / top-p
│   └── engine.py             #   EngineCore（step 循环）+ LLMEngine + AsyncLLMEngine
├── executor/                 # 执行层（拓扑可变，可插拔）
│   ├── executor.py           #   Executor 抽象：UniProc / MultiProc / 分布式多机
│   ├── worker.py             #   Worker（1 GPU 1 进程，rank/local_rank，加载分片权重+前向）
│   └── launcher.py           #   进程启动器（单机 spawn / 多机 SSH + init_process_group）
├── comm/                     # 通信层
│   └── dist.py               #   NCCL 进程组初始化 + 集合通信封装（all-reduce/all-gather/P2P）
├── server/                   # 服务化
│   ├── protocol.py           #   OpenAI 兼容 schema
│   ├── app.py                #   FastAPI /v1/chat/completions + SSE
│   └── metrics.py            #   QPS / TTFT / TPOT / 吞吐
└── utils/
```

## 3. 并行设计

### 3.1 张量并行 TP（单机多卡 / 跨机跑大模型）

- **权重分片**：`Attention` 的 Q/K/V/O 投影、`MLP` 的 gate/up/down 按输出维切到 `tp_size` 份。
- **列并行**（QKV、gate/up）：各 rank 算自己那一段；**行并行**（O、down）：算完 `all-reduce` 求和。
- **KV 头分片**：`num_kv_heads` 分到 `tp_size` 个 rank，每个 rank 的 KV cache 只存 `num_kv_heads/tp` 个头 → 显存按 TP 线性摊薄。
- **每层通信**：MLP 的 down + attention 的 O 各 1 次 all-reduce（或 KV 头 all-gather）。

### 3.2 流水线并行 PP（超大模型 / 跨机）

- `num_hidden_layers` 分到 `pp_size` 个 stage，每 stage 只持有一部分层 + 自己的 KV cache。
- stage 间 **P2P send/recv** 传激活；调度用 micro-batch（GPipe 全同步 → 1F1B）消 bubble。

### 3.3 数据并行 DP（小模型的实际提速手段）

- 模型全量复制到 `dp_size` 个 rank（跨卡/跨机），调度器按负载均衡分请求，推理阶段几乎无集合通信。

### 3.4 组合拓扑

- `world_size = tp × pp × dp`，用 **process group / device mesh** 划分：TP 组内集合通信、PP 组内 P2P、DP 组间独立。
- 关键抽象：**executor 层对引擎核屏蔽拓扑** —— 引擎核只看到"一个逻辑模型 + 一个逻辑 KV cache"，具体分片由 `ParallelConfig` + executor 决定。

## 4. 进程模型

| 拓扑 | 进程形态 | 启动方式 |
|------|---------|---------|
| 单机单卡 | 单进程（UniProcExecutor） | `python -m nanoinfer` |
| 单机多卡 | 多 Worker 进程（MultiProcExecutor） | `torch.multiprocessing` spawn |
| 多机多卡 | 每节点多 Worker + 1 引擎进程 | 自写 launcher：各节点拉起进程 + `init_process_group("nccl", tcp://...)`，NCCL 走 RDMA/TCP |

## 5. 数据流

```
HTTP → tokenize → Engine.add_request → Scheduler.schedule() → Batch
  → Executor.dispatch(Batch) → 各 Worker（TP 分片前向 + 集合通信 / PP 流水线 / DP 独立）
  → ModelRunner → logits（TP 下 all-reduce 后归并）
  → Sampler → token → Sequence 更新 → detokenize → SSE/final
```

引擎核的 `step()` 三阶段（与 vLLM 一致）：

1. **Schedule** —— 选出本步跑的请求（decode + chunked prefill）。
2. **Forward** —— 把 batch 展平成一条"超级序列"，靠 position + attention mask 隔离各序列。
3. **Postprocess** —— 追加采样 token → detokenize → 检查停止条件 → 完成则释放 KV 块。

停止条件：超长、采样到 EOS、命中 stop_token_ids、命中 stop 字符串。

## 6. 构建顺序（DP 先行）

| 波次 | 交付 | 验证 |
|------|------|------|
| W0 单卡引擎 | 从零模型 + 分页 KV + scheduler + sampler + step 循环 + 单请求 CLI | 与 transformers 数值对齐（0.6B） |
| W1 服务化 + DP | OpenAI API + SSE + DP 多副本 + 负载均衡 | 并发吞吐、与单卡结果一致 |
| W2 TP | 分片加载 + 集合通信 + KV 头分片 | 单机多卡跑 7B+，数值对齐单卡 |
| W3 PP | 层分片 + P2P 流水线 | 跨机跑超大模型 |
| W4 优化 | prefix caching / chunked prefill / CUDA Graph / 量化 / 投机采样 | benchmark 对比 vLLM |

## 7. 其余默认决策

1. **KV cache**：分页（block）为唯一实现，W0 即用分页（分页本就是分布式 KV 的基础，不做"连续→分页"过渡）。
2. **模型范围**：从零实现先覆盖 Qwen3 架构（后续按需扩展 llama 等），权重加载走 safetensors 分片。
3. **采样**：greedy / temperature / top-k / top-p 起步，penalties 后续加。
4. **调度**：FCFS 起步，优先级 + 抢占在 W2 补。
5. **配置**：全程 frozen dataclass，无全局状态。

## 附：参考（vLLM V1 架构要点）

- **进程架构**：API Server（HTTP+分词+流式，ZMQ）/ Engine Core（调度器+KV 管理，busy loop）/ GPU Worker（1 GPU 1 进程）/ DP Coordinator（条件）。
- **Scheduler**：token 预算制（`max_num_batched_tokens`/step），取消 prefill/decode 分离，`{request_id: num_tokens}` 表示，FCFS/优先级，抢占。
- **KV Cache Manager**：`free_block_queue` 空闲块池 + `allocate_slots`（默认 16 token/块）+ `free` 归还，分页索引 token → KV 块。
- **设计哲学**：单个 `VllmConfig` 处处下传（可扩展）；模型构造签名统一（一致性）；权重分片/量化在初始化时做（省显存）。
