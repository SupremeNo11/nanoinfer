# nanoinfer 开发计划（修订版）

> 项目方向：生产级分布式 LLM 推理引擎，支持 **单机单卡 / 单机多卡 / 多机多卡**。
> 架构设计见 [ARCHITECTURE.md](ARCHITECTURE.md)；本文件管「按什么顺序做什么 + 验收标准」。
> 基准模型：Qwen3-0.6B（正确性验证，已下载至 `models/Qwen3-0.6B`）+ 更大模型（TP/PP 规模化验证）。

---

## 一、项目定位与目标

从零实现（不使用 transformers 的模型类，仅复用其权重与分词器）一套可分布式部署的推理引擎：

1. **模型结构**：从零实现 Qwen3-0.6B，且为 TP/PP 分片预留接口。
2. **推理引擎**：分页 KV Cache + 连续批处理 + 调度器 + 采样 + 服务化。
3. **分布式**：DP 数据并行 → TP 张量并行 → PP 流水线并行，覆盖单机多卡与多机多卡。
4. **性能优化**：吞吐/延迟对标 vLLM，产出对比数据。

> 关键技术决策（已与用户锁定）：
> - 并行策略：TP/PP/DP 全都要（面向大模型）。
> - 运行时：`torch.distributed + NCCL + 自写 launcher`（不引入 Ray）。
> - 构建顺序：DP 先行，TP/PP 作为可插拔阶段后补。

---

## 二、总体路线（DP 先行的五波次）

```
W0 单卡引擎 ──► W1 服务化 + DP ──► W2 TP ──► W3 PP ──► W4 性能优化
  正确性地基        提吞吐           大模型      超大模型      对标 vLLM
```

每波次都有可独立验证的交付物；上游波次的正确性是下游波次的验证基线。

---

## 三、W0 单卡引擎（正确性地基）

**目标**：从零实现 Qwen3-0.6B + 分页 KV Cache + 调度器 + 采样 + step 循环，单请求生成可跑且与 HuggingFace 数值对齐。

### 任务清单

- [ ] **W0.1 配置层**：`ModelConfig` / `CacheConfig` / `SchedulerConfig` / `ParallelConfig` / `SamplingParams`（全程 frozen dataclass，显式下传，无全局状态）。
- [ ] **W0.2 架构梳理**：阅读 `config.json`，梳理 Qwen3-0.6B 参数（28 层、hidden 1024、16Q/8KV GQA、head_dim 128、intermediate 3072、RoPE θ=1e6、SwiGLU、RMSNorm、tie_word_embeddings）。
- [ ] **W0.3 分词与 Embedding**：复用 `tokenizer.json` / `vocab.json` / `merges.txt`；实现 Embedding 层（含 tie 权重）。
- [ ] **W0.4 RMSNorm 与 SwiGLU MLP**：`gate/up/down` 三投影，`silu(gate)*up`（预留 TP 列/行并行接口）。
- [ ] **W0.5 RoPE**：旋转位置编码，预计算 cos/sin 表，`apply(q, k, positions)`。
- [ ] **W0.6 GQA 注意力**：`q/k/v/o` 四投影 + KV 头广播对齐 + causal mask（预留 TP 的 KV 头分片接口）。
- [ ] **W0.7 组装模型**：DecoderLayer + 完整 `Qwen3ForCausalLM`（embed → 28 层 → norm → lm_head，tie 处理）。
- [ ] **W0.8 权重加载**：`safetensors` 直读 + 键名映射（`model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` 等）+ bf16 转换（shard-at-init 预留）。
- [ ] **W0.9 分页 KV Cache 管理器**：block 分配/释放（`allocate_slots` / `free`），预留 TP 下 KV 头分片。
- [ ] **W0.10 Sequence/Request**：`SequenceStatus`（WAITING/RUNNING/FINISHED/STOPPED）+ 块表 + 采样参数。
- [ ] **W0.11 调度器**：waiting/running 双队列 + FCFS；显式 prefill/decode 两阶段（W4 再演进到统一 token 预算）。
- [ ] **W0.12 ModelRunner**：`Batch + KV Cache → 前向 → logits`，`torch.inference_mode()`，取各序列末位 logits。
- [ ] **W0.13 Sampler**：greedy / temperature / top-k / top-p。
- [ ] **W0.14 step 循环 + CLI**：`schedule → forward → postprocess` 三阶段，`python -m nanoinfer` 单请求生成。
- [ ] **W0.15 验证**：与 HF Transformers 数值对比（同 seed 下 logits 误差 < 1e-4，生成文本一致）。

### 交付物

- `src/config.py` + `src/model/`（从零实现）+ `src/engine/`（分页 KV/scheduler/sampler/runner/step）
- `tests/` 数值对比测试
- `python -m nanoinfer` 可跑通单请求生成

---

## 四、W1 服务化 + DP

**目标**：OpenAI 兼容 HTTP API + 流式输出；DP 数据并行多副本提吞吐。

### 任务清单

- [ ] **W1.1 OpenAI 兼容协议**：pydantic 定义 `/v1/chat/completions` 的 request/response/delta schema。
- [ ] **W1.2 FastAPI 服务**：`app.py` + Qwen3 chat template + SSE 流式。
- [ ] **W1.3 并发安全 + 监控**：多请求隔离；QPS / TTFT / TPOT / 吞吐计数。
- [ ] **W1.4 AsyncLLMEngine**：同步 `Engine.step()` 的 asyncio 包装，增量 detokenize 推送。
- [ ] **W1.5 DP 数据并行**：模型复制到 `dp_size` 个 rank + 请求负载均衡 + 进程组。
- [ ] **W1.6 launcher（单机）**：`torch.multiprocessing` spawn 多 worker。
- [ ] **W1.7 验证**：并发请求吞吐正确，DP 输出与单卡结果一致。

### 交付物

- `src/server/` + `src/executor/`（UniProc/MultiProc）+ `src/comm/`（进程组初始化）
- 阶段报告：调度策略说明 + 并发/DP 基准数据

---

## 五、W2 张量并行 TP

**目标**：单机多卡跑 7B+ 大模型（原 T3.6 前移为核心波次）。

### 任务清单

- [ ] **W2.1 分片加载**：TP 列并行（QKV、gate/up）/ 行并行（O、down），shard-at-init。
- [ ] **W2.2 NCCL 通信**：进程组初始化 + `all-reduce` / `all-gather` 封装。
- [ ] **W2.3 模型 TP 改造**：Attention 的 KV 头按 rank 分片、MLP 列/行并行。
- [ ] **W2.4 分页 KV 的 TP 分片**：每 rank 只存 `num_kv_heads/tp` 个头。
- [ ] **W2.5 验证**：TP 输出与单卡数值对齐（单机多卡跑 7B+）。

### 交付物

- `src/model/` 分片能力 + `src/comm/` 集合通信 + `src/executor/` TP 拓扑

---

## 六、W3 流水线并行 PP

**目标**：跨机跑超大模型。

### 任务清单

- [ ] **W3.1 层分片**：`num_hidden_layers` 分到 `pp_size` 个 stage，每 stage 独立 KV cache。
- [ ] **W3.2 P2P 通信 + 调度**：stage 间 send/recv，micro-batch（GPipe → 1F1B）消 bubble。
- [ ] **W3.3 多机 launcher**：各节点拉起进程 + `init_process_group("nccl", tcp://...)`，NCCL 走 RDMA/TCP。
- [ ] **W3.4 验证**：PP 输出与单卡对齐 + 多机吞吐测试。

### 交付物

- `src/executor/` 多机拓扑 + `src/comm/` P2P + launcher 多机启动协议

---

## 七、W4 性能优化

**目标**：吞吐（tokens/s）与延迟（TTFT/TPOT）对标 vLLM。

### 任务清单

- [ ] **W4.1 prefix caching + chunked prefill**：演进到统一 token 预算调度（取消显式 prefill/decode）。
- [ ] **W4.2 算子融合**：fused RMSNorm+QKV、fused attention、GQA 高效实现。
- [ ] **W4.3 CUDA Graph**：捕获 decode 阶段，减少 kernel launch 开销。
- [ ] **W4.4 量化**：INT8 / INT4（GPTQ 或 AWQ），评估精度损失与加速比。
- [ ] **W4.5 投机采样**（可选，进阶项）。
- [ ] **W4.6 benchmark**：标准化脚本，对比优化前后与 vLLM 基线，产出报告。

### 交付物

- 各优化项的独立实现与开关（可一键回退）
- benchmark 报告（吞吐 / 延迟 / 显存 / 精度损失对比表）

---

## 八、目录结构（对齐 ARCHITECTURE.md）

```
nanoinfer/
├── docs/                    # 文档（PLAN / USAGE / ARCHITECTURE）
├── models/                  # 权重目录（.gitignore 忽略）
│   └── Qwen3-0.6B/
├── src/nanoinfer/
│   ├── config.py            # 配置层级（frozen dataclass）
│   ├── model/               # 从零模型（config/norm/rope/attention/mlp/layer/model/loader）
│   ├── engine/              # 引擎核（config/sequence/scheduler/kv_cache/runner/sampler/engine）
│   ├── executor/            # 执行层（executor/worker/launcher）
│   ├── comm/                # 通信层（dist：NCCL 进程组 + 集合通信）
│   ├── server/              # 服务化（protocol/app/metrics）
│   └── utils/
├── scripts/
│   └── download_model.py
├── benchmarks/              # 基准脚本与结果
├── tests/                   # 正确性与性能测试（镜像 src 结构）
├── pyproject.toml
└── .gitignore               # models/、*.safetensors、.venv 等
```

> 说明：`models/` 与权重文件不入 git，换环境时 `python scripts/download_model.py` 重新获取。

---

## 九、环境与部署

本项目用 [uv](https://docs.astral.sh/uv/) 管理（依赖解析 + 锁文件 + 虚拟环境一体化），Python 3.12。

- **单机单卡/多卡**：PyTorch CUDA 版；多卡用 `torch.multiprocessing` spawn。
- **多机多卡**：自写 launcher 在各节点拉起进程，`init_process_group("nccl", tcp://...)`，NCCL 走 RDMA（InfiniBand）或 TCP。
- **依赖**：`transformers`（仅分词器 + 数值基线）、`safetensors`（权重）、`fastapi`/`uvicorn`（服务化，extras: server）、`pytest`（dev）。
- **对比基线**：vLLM 作为优化参考与性能对标。

### 常用命令

```bash
uv sync --all-extras                          # 创建 .venv 并安装全部依赖
uv run python scripts/download_model.py       # 下载模型权重
uv run python -m nanoinfer --model models/Qwen3-0.6B   # 单请求生成（W0）
uv run pytest                                 # 运行测试
```

---

## 十、测试与验证策略

- **正确性（核心）**：每个波次与单卡 / Transformers 输出对比。数值规则：同 seed 同参数下 logits 相对误差 < 1e-4、生成文本一致。
- **分布式一致性**：TP/PP/DP 输出必须与单卡结果对齐（W1~W3 各自的验证任务）。
- **性能测试**：固定 prompt 长度与并发数的标准化脚本，记录 TTFT / TPOT / 吞吐 / 显存。
- **可回退**：所有优化必须有"关闭优化也能跑通"的开关。

---

## 十一、里程碑

| 里程碑 | 内容 | 完成标志 |
|--------|------|---------|
| M1 | W0 单卡引擎 | 与 Transformers 输出一致，`python -m nanoinfer` 可跑 |
| M2 | W1 服务化 + DP | OpenAI API 并发请求吞吐正确，DP 结果一致 |
| M3 | W2 TP | 单机多卡跑 7B+，输出对齐单卡 |
| M4 | W3 PP | 跨机跑超大模型，输出对齐单卡 |
| M5 | W4 优化 | 吞吐相对基线显著提升（或达 vLLM 的 60%+），量化精度损失 < 1% |

---

## 十二、执行顺序建议

1. W0 是地基，务必保证正确性（数值对齐是后续一切的前提）。
2. W1 在 W0 上迭代，先单线程跑通再上并发与 DP。
3. W2/W3 是分布式核心，先单机 TP 验证再跨机 PP。
4. W4 优先 prefix caching / chunked prefill 与算子融合（收益最直接），量化与投机采样视硬件推进。
5. 每波次结束更新 `docs/` 阶段报告，沉淀 benchmark 数据。
