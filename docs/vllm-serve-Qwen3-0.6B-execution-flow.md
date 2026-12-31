# `vllm serve Qwen/Qwen3-0.6B --dtype bfloat16` 代码执行顺序

在 vLLM 里，这条命令是一条从「CLI 入口 → 配置 → 引擎进程 → 模型加载 → HTTP 服务」的链路。下面按代码实际顺序说明，函数名和文件均已核对。

## 一、启动阶段

### 1. CLI 入口

`vllm/entrypoints/cli/main.py: main()`

- `cli_env_setup()` 做环境初始化
- 导入并注册所有子命令，`serve` 绑定到 `ServeSubcommand`
- `args.dispatch_function(args)` 分发到 `ServeSubcommand.cmd`

### 2. serve 子命令

`vllm/entrypoints/cli/serve.py: ServeSubcommand.cmd()`

- `args.model = args.model_tag`（把位置参数 `Qwen/Qwen3-0.6B` 写进 model）
- 未使用 grpc/headless/多 API server，走默认单机单 API server 分支：`uvloop.run(run_server(args))`

### 3. API server 启动

`vllm/entrypoints/launchers/api_server/entry.py`

- `run_server()` → `run_server_worker()`
- `setup_server()` 建监听 socket
- 进入 `build_async_engine_client()` 上下文，开始构建引擎

### 4. 参数 → 配置

`vllm/engine/arg_utils.py`

- `AsyncEngineArgs.from_cli_args(args)`：把 argparse 结果映射成 `AsyncEngineArgs`
- `engine_args.create_engine_config()`：生成 `VllmConfig`，内部依次构造 `ModelConfig`（读 HF config、tokenizer、dtype=bf16 等）、`CacheConfig`、`ParallelConfig`、`SchedulerConfig`、`DeviceConfig` 等

### 5. 建异步引擎客户端

`vllm/v1/engine/async_llm.py: AsyncLLM.from_vllm_config()`

- 建 `InputProcessor`（原始输入 → EngineCoreRequest）
- 建 `OutputProcessor`（EngineCoreOutputs → RequestOutput）
- `EngineCoreClient.make_async_mp_client()` 准备引擎核心进程

### 6. 拉起引擎核心进程

`vllm/v1/engine/core_client.py: MPClient.__init__()`

- 建 ZMQ 的 input/output socket
- `launch_core_engines()` → `CoreEngineProcManager` fork 出 engine core 子进程
- 阻塞等待每个 core 发 ready 消息（这段时间就是权重加载期）

### 7. 引擎核心初始化

`vllm/v1/engine/core.py: EngineCore.__init__()`

- `executor_class(vllm_config)`：`Executor.get_class` 选 executor（单卡默认 `UniProcExecutor` / `MultiprocExecutor`）
- `_initialize_kv_caches()`：先 `determine_available_memory()` 用 profiler 跑模型测显存峰值，再算 KV cache 大小并分配
- 建 `Scheduler` 调度器
- `model_executor.compile_or_warm_up_model()`：编译/warmup（CUDA graph 等）
- 进入 `run_busy_loop()` 主循环

### 8. 权重真正加载

`vllm/v1/worker/gpu/model_runner.py: GPUModelRunner.load_model()`

- executor 里的 worker 创建 `GPUModelRunner`
- `get_model_loader(...).load_model()` 从 HuggingFace 下载/加载 `Qwen3-0.6B` 权重到显存

### 9. 服务就绪

回到 `entry.py: build_and_serve()`

- `build_app()` 建 FastAPI app
- `init_app_state()` 把 engine_client 挂到 app.state
- `serve_http()` 用 uvicorn 开始监听，此时 `http://localhost:8000` 可用了

## 二、请求处理阶段（以 /v1/chat/completions 为例）

1. 路由：`vllm/entrypoints/openai/chat_completion/api_router.py: create_chat_completion`
2. handler 调 `engine_client.generate()`（`vllm/v1/engine/async_llm.py: generate()`）
   - `add_request()` → `InputProcessor` 把 prompt 处理成 `EngineCoreRequest`
   - 通过 ZMQ 发给 engine core 子进程
3. 子进程主循环 `core.py: run_busy_loop()`
   - `_process_input_queue()` 收请求 → scheduler
   - `step()`：`scheduler.schedule()` → `model_executor.execute_model()`（GPU 前向）→ `sample_tokens()`（采样）→ `scheduler.update_from_output()`
   - 结果写回 output socket
4. API 进程后台 `output_handler` 任务把 `EngineCoreOutputs` 经 `OutputProcessor` 转成 `RequestOutput`，push 进每请求队列
5. `generate()` 的 async generator 逐个 yield，`StreamingResponse` 以 SSE 流式返回给客户端

## 总结

一句话概括：**API 进程（FastAPI）和引擎进程（EngineCore）通过 ZMQ 分离**，前者负责 HTTP、输入/输出处理，后者跑 `调度 → 前向 → 采样` 的忙循环，权重加载发生在引擎子进程初始化阶段。
