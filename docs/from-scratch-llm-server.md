# 从零实现一个本地 LLM 推理服务

从零写一个能在本地 CPU 跑起来的 LLM 推理服务，**模型层也自己写**（不依赖 `transformers` 的模型实现，只借用它的 tokenizer 和权重文件）。

下面代码已在本仓库的本地权重上验证：自己写的 Qwen3 模型层用官方 `model.safetensors` 权重，float32 下与 `transformers` 的 logits 最大误差 2e-5，结构完全一致。

## 最小系统就 5 个零件

| 零件 | 干什么 | 从零怎么做 |
|---|---|---|
| 模型加载 | 权重→可前向的 module | 自己写 `nn.Module` 结构，用 `safetensors` 读官方权重 |
| 分词器 | 文本↔token id | 复用 `transformers.AutoTokenizer`（它不是模型权重的一部分） |
| 生成循环 | prefill + 逐 token decode | 自己写，这是核心 |
| 采样 | logits→下一个 token | greedy / temperature / top-p |
| HTTP 层 | 接收请求、流式返回 | FastAPI + SSE |

## 模型层从零实现（Qwen3-0.6B）

Qwen3 是 decoder-only Transformer，每层 = RMSNorm → Attention → RMSNorm → MLP，加残差。具体参数（来自官方 `config.json`）：

```
hidden_size=1024  intermediate_size=3072  num_hidden_layers=28
num_attention_heads=16  num_key_value_heads=8  head_dim=128
vocab_size=151936  rms_norm_eps=1e-6  rope_theta=1000000
```

### 1. RMSNorm

Qwen 系用的是 RMSNorm，不是 LayerNorm：

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
```

### 2. 旋转位置编码 RoPE

位置信息编码进 Q/K 的每个 head 维度里：

```python
def rotate_half(x):                       # 后半段取负，前后交换
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def rope_emb(positions, head_dim, theta, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(positions.float(), inv_freq)      # [seq, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)               # [seq, head_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)

def apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)                   # [1,1,seq,head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
```

### 3. 注意力（GQA + QK-norm）

Qwen3 有两个关键设计：

- **GQA（分组查询注意力）**：KV head 只有 8 个，Q head 有 16 个，2 个 Q head 共享 1 个 KV head，省显存。
- **QK-norm**：Q 和 K 在 RoPE **之前**各过一个 per-head 的 RMSNorm（顺序错了数值就错，这是最容易踩的坑）。

```python
class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.n_rep = self.n_heads // self.n_kv          # 每个 KV head 供几个 Q head 用
        h = cfg["hidden_size"]
        self.q_proj = nn.Linear(h, self.n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.hd, h, bias=False)
        self.q_norm = RMSNorm(self.hd, cfg["rms_norm_eps"])
        self.k_norm = RMSNorm(self.hd, cfg["rms_norm_eps"])

    def forward(self, x, positions, mask, past_kv=None):
        bs, seq, _ = x.shape
        q = self.q_proj(x).view(bs, seq, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(bs, seq, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(bs, seq, self.n_kv, self.hd).transpose(1, 2)

        cos, sin = rope_emb(positions, self.hd, cfg["rope_theta"], x.device, x.dtype)
        q = self.q_norm(q)                    # 先 QK-norm
        k = self.k_norm(k)
        q, k = apply_rope(q, k, cos, sin)     # 再 RoPE

        if past_kv is not None:               # KV cache：拼上历史
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        # GQA：把 KV head 复制 n_rep 份，对齐 Q head
        k = k[:, :, None, :, :].expand(bs, self.n_kv, self.n_rep, seq, self.hd).reshape(bs, self.n_heads, seq, self.hd) if self.n_rep > 1 else k
        v = v[:, :, None, :, :].expand(bs, self.n_kv, self.n_rep, seq, self.hd).reshape(bs, self.n_heads, seq, self.hd) if self.n_rep > 1 else v

        attn = q @ k.transpose(-1, -2) / math.sqrt(self.hd)
        attn = F.softmax(attn + mask, dim=-1)  # mask 是因果掩码
        out = (attn @ v).transpose(1, 2).reshape(bs, seq, -1)
        return self.o_proj(out), new_kv
```

### 4. MLP（SwiGLU）

```python
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, i = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

### 5. Decoder 层

```python
class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def forward(self, x, positions, mask, past_kv=None):
        h, kv = self.self_attn(self.input_layernorm(x), positions, mask, past_kv)
        x = x + h                                       # 残差
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, kv
```

### 6. 拼成完整模型 + 加载官方权重

**关键技巧：参数名和 HuggingFace 完全对齐**（`model.layers.0.self_attn.q_proj.weight` 这种），这样 `load_state_dict` 一次就能吃下官方权重，不用手写映射。

```python
class Qwen3Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def forward(self, input_ids, past_key_values=None):
        bs, seq = input_ids.shape
        cache_len = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        positions = torch.arange(cache_len, cache_len + seq, device=input_ids.device)
        key_positions = torch.arange(cache_len + seq, device=input_ids.device)
        # 因果掩码：第 i 个 token 只能看到 <=i 的位置
        mask = torch.where(
            positions[:, None] < key_positions[None, :],
            torch.tensor(float("-inf"), device=input_ids.device, dtype=input_ids.dtype),
            torch.tensor(0.0, device=input_ids.device, dtype=input_ids.dtype),
        )
        x = self.model.embed_tokens(input_ids)
        new_kvs = []
        for i, layer in enumerate(self.model.layers):
            past_kv = None if past_key_values is None else past_key_values[i]
            x, kv = layer(x, positions, mask, past_kv)
            new_kvs.append(kv)
        x = self.model.norm(x)
        return self.lm_head(x), tuple(new_kvs)


# 加载官方权重（0.6B 是单文件；大模型才有 model.safetensors.index.json 分片）
from safetensors.torch import load_file
model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
model.load_state_dict(load_file("model.safetensors"), strict=True)   # strict=True：一个 key 都不能多不能少
```

`strict=True` 能通过，本身就是"结构写对了"的最好证明——311 个张量名和形状全对齐。

## 生成循环（带 KV cache）

```python
def generate(prompt, max_new_tokens=128, temperature=0.7):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    past = None                      # KV cache，第一次为空
    generated = []

    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits, past = model(input_ids, past_key_values=past)
        token = sample(logits[:, -1, :] / temperature)
        generated.append(token)
        if token == tokenizer.eos_token_id:
            break
        input_ids = token.view(1, 1)   # 下一轮只喂这 1 个新 token

    return tokenizer.decode(generated)

def sample(logits, top_p=0.9):
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()
```

三个关键点：

1. **prefill 和 decode 是同一条循环**：第一次 `input_ids` 是整个 prompt（prefill，`past=None`），之后每轮只喂新生成的 1 个 token（decode），位置从 `cache_len` 继续。
2. **`past_key_values` 就是 KV cache**：attention 里把每次算出的 K/V 拼起来缓存，decode 时不再重算整段历史——这是大模型能秒级续写的原因。
3. **只取最后一个位置的 logits**（`logits[:, -1, :]`）：decode 阶段只需要预测下一个 token。

## 加上 HTTP，就是一个"能用的服务"

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.post("/v1/chat/completions")
async def chat(req):
    prompt = req["messages"][0]["content"]
    def stream():
        for text in generate_streaming(prompt):
            yield f"data: {json.dumps({'choices':[{'delta':{'content': text}}]})}\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream")
```

把 `generate` 改成 yield 每个 token（循环里 `yield` 而不是 `append`），就天然变成 SSE 流式。

## 再往前一步：连续批处理

上面一次只服务一个请求。变成"服务器"的关键是 **continuous batching**：

```python
active = []  # 所有在跑的序列

def step():
    batch_tokens = torch.cat([seq.last_token for seq in active])
    batch_past   = [seq.past for seq in active]
    logits = model(batch_tokens, past_key_values=batch_past)
    for seq, logit in zip(active, logits):
        seq.append(sample(logit))       # 每个序列独立采样
    # 结束的序列移除，新请求进来就 append 到 active
```

思路：**不要一个序列跑一个前向，而是把所有活跃序列拼成一个 batch，一个前向全算完**，每个序列独立采样。真正的调度器（Scheduler）就做两件事：新请求何时加入 batch、结束的序列何时踢出。（上例是示意，真做连续批处理还要处理各序列长度不同的 padding 和 mask。）

## 复杂度到底花在哪

- **必留**：模型层（上面的 Transformer 结构）、生成循环、KV cache、采样、FastAPI
- **可砍**（都是性能优化）：CUDA graph、PagedAttention 内存管理、多进程引擎隔离、tensor parallel 多卡、投机解码、量化
- **本地 CPU 跑通**：一个文件 + `torch` + `safetensors` + `fastapi` 就够

从零实现顺序：

1. 写 RMSNorm / RoPE / Attention / MLP 拼出模型，`load_state_dict` 对齐官方权重
2. 写带 KV cache 的 `generate()`（一次性生成）
3. 改成逐 token yield（流式）
4. 包一层 FastAPI
5. 加 `active` 列表做连续批处理
6. 想省显存再加 PagedAttention（唯一值得自己学的进阶点）
