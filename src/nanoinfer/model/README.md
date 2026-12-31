# LLM结构
---
[LLM结构可视化](https://bbycroft.net/llm)

LLM主要包括以下几个结构：
1. embedding
2. Layer Norm
3. Self Attention
4. Projection
5. MLP
6. Transformer
7. Softmax


## RMSNorm
---
RMSNorm是现在LLM主流使用的归一化手段

**公式：**

$$
\text{RMSNorm}(x) = \gamma \cdot \frac{x}{\text{RMS}(x)}
$$

其中(均方根)：

$$
\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

**为什么RMSNorm比LayerNorm更加有效？**

LayerNorm的主要作用是来自缩放（除以某个统计量），而不是中心化（减均值）。RMSNorm去掉了中心化步骤，保留了核心的缩放作用。

**优点：**
- 减少大约50%的计算量
- 减少50%的参数量
- 实验效果相当甚至更好（相比LayerNorm）

## 旋转位置编码RoPE
---
Transformer的核心是矩阵乘法，计算本身是位置无关的，打乱输出顺序输出也是乱的。为了分清谁在前、谁在后，需要注入位置信息。

**位置编码的演进：**
- 绝对位置编码（GPT-1/2）       -->学习固定位置向量，直接加到embedding
- 正弦位置编码（Transformer）   -->用sin/cos生成位置向量，加到embedding
- 相对位置编码（T5, ALiBi）     -->在attention位置上加分数
- RoPE(LLama,Qwen)             -->旋转Q和V向量 主流

![RoPE](imgs/rope.png)

1. 为什么需要位置编码？（“我咬狗” vs “狗咬我”）
句子里的词顺序变了，意思完全变了。但 Attention 算关联度时，本质上是拿词的向量做点积（可以粗略理解成算“方向有多一致”）。如果光看词本身，模型分不清谁在前、谁在后。

以前的做法是给每个词硬贴一个位置标签（做加法），比如“第 1 个词 + 位置 1 的向量”。
RoPE 换了个思路：不靠做加法贴标签，而是靠“转圈”。

2. 核心画面：把词向量想象成“指针”，位置就是“转的角度”
想象每个词的向量都是一根箭头（指针）：

- 第 0 个词（位置 0）：指针不转（转 0 度）。
- 第 1 个词（位置 1）：指针顺时针转一点（比如转 10°）。
- 第 2 个词（位置 2）：指针再转一点（比如转 20°）。
- 第 m 个词（位置 m）：指针转 m 份角度。
神奇的地方来了：
两根指针之间的夹角差，只跟它们转了几步的差值有关！
比如指针转了 20° 和指针转了 50°，它们俩相差 30°；就算整句话往后挪 100 个字，一个转了 1020°，一个转了 1050°，它们之间的相对夹角还是 30°。

在 Attention 里，两个向量算点积时，结果天然跟它们的夹角有关。于是，两个词算相关性时，“它们隔了几个词（相对距离 m - n）”就顺便算进去了。这就是 RoPE 最核心的魔法。

3. 为什么不是只转一个圈，而是“好几个指针一起转”？
如果只转一个角度，句子一长就容易绕晕、分不清距离（就像钟表只有一根针，很难同时看清秒和小时）。

### RoPE（旋转位置编码）核心原理与实现详解

> **核心思想**：通过将 Q/K 向量的维度两两配对，并依据位置索引进行二维平面旋转，使 Attention 点积自然具备**相对位置感知能力**。

---

#### Step 1：计算 `head_dim` 维度上的旋转频率 `inv_freq`

RoPE 的第一步是为 Q/K 向量的每个维度对分配一个**旋转频率**。

以 `head_dim = 128` 为例，将 128 维向量分成 **64 对**，每对使用不同频率的 $\theta$：

$$
\begin{aligned}
\theta_0 &= 1 / \text{base}^{(0/128)}   &&\rightarrow \text{频率最高，旋转最快（捕捉近距离关系）} \\
\theta_1 &= 1 / \text{base}^{(2/128)}   &&\rightarrow \\
\theta_2 &= 1 / \text{base}^{(4/128)}   &&\rightarrow \\
&\ \ \vdots \\
\theta_{63} &= 1 / \text{base}^{(126/128)} &&\rightarrow \text{频率最低，旋转最慢（捕捉远距离关系）}
\end{aligned}
$$

> **直觉类比**：如同钟表——秒针转得快（高频，感知短间隔），时针转得慢（低频，感知长间隔）。64 个频率组合在一起，可以精确编码任意位置。

```python
# inv_freq 形状: (head_dim / 2,) = (64,)
inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
#                           [0, 2, 4, ..., 126] / 128
# 结果: [1.0, 0.93, 0.87, ..., 0.00001]  ← 从高频到低频
```

> **说明**：`base` 通常取 `10000`（原始 Transformer）或 `1000000`（Qwen3 长上下文）。`base` 越大，低频成分变化越慢，可编码的最大距离越远。

---

#### Step 2：乘以位置 ID，得到每个位置的旋转角度

将步骤 1 的频率向量与位置索引 `[0, 1, 2, ..., seq_len-1]` 做**外积**，得到每个位置在每个维度对上的旋转角度：

```text
                        inv_freq (64 个频率)
                    θ₀      θ₁      θ₂     ...   θ₆₃
位置 0:          0·θ₀    0·θ₁    0·θ₂    ...   0·θ₆₃     ← 不旋转
位置 1:          1·θ₀    1·θ₁    1·θ₂    ...   1·θ₆₃     ← 旋转一点
位置 2:          2·θ₀    2·θ₁    2·θ₂    ...   2·θ₆₃     ← 旋转更多
  ...
位置 m:          m·θ₀    m·θ₁    m·θ₂    ...   m·θ₆₃
```

```python
# 位置索引
t = torch.arange(seq_len, dtype=torch.float32)  # [0, 1, 2, ..., seq_len-1]

# 外积: (seq_len,) × (head_dim/2,) → (seq_len, head_dim/2)
freqs = torch.outer(t, inv_freq)
# freqs[m, i] = m × θ_i，表示位置 m 在第 i 个维度对上的旋转角度
```

---

#### Step 3：计算 `cos` 和 `sin` 值

将角度矩阵复制一份（匹配完整的 `head_dim`），然后计算 `cos` 和 `sin`：

```python
# 复制以匹配 head_dim: (seq_len, head_dim/2) → (seq_len, head_dim)
emb = torch.cat((freqs, freqs), dim=-1)

# 计算 cos/sin: (seq_len, head_dim)
cos = emb.cos()   # cos(m·θ_i) 矩阵
sin = emb.sin()   # sin(m·θ_i) 矩阵
```

> **为什么要 `cat` 复制？**  
> 因为每对维度共享同一个频率。`head_dim=128` 分成 64 对，每对 $(x_0, x_1)$ 使用同一个 $\theta$，因此 `cos/sin` 需要扩展为 128 维以支持逐元素操作。

---

#### Step 4：旋转矩阵乘法

有了每个位置的 `cos/sin` 值后，即可对 Q/K 向量执行旋转。

##### 1. 二维旋转的数学原理

对于一对维度 $(x_0, x_1)$，位置 $m$ 的旋转矩阵为：

$$
\begin{bmatrix}
\cos(m\theta) & -\sin(m\theta) \\
\sin(m\theta) & \cos(m\theta)
\end{bmatrix}
\begin{bmatrix}
x_0 \\
x_1
\end{bmatrix}
=
\begin{bmatrix}
x_0\cos(m\theta) - x_1\sin(m\theta) \\
x_0\sin(m\theta) + x_1\cos(m\theta)
\end{bmatrix}
$$

对于高维向量（`head_dim=128`），64 对维度各自独立旋转（互不干扰），等价于一个**分块对角矩阵**。

##### 2. PyTorch 的高效实现

论文描述的是相邻维度配对 $(0,1), (2,3), \dots$，但 PyTorch 实际采用**前后半配对**：将向量分为前半 `x[:64]` 和后半 `x[64:]`，配对为 $(0,64), (1,65), (2,66), \dots$

> ⚡ **原因**：利用连续内存访问，避免交错索引带来的性能开销。

```python
def rotate_half(x):
    """将前半部分和后半部分交换并取反"""
    x1 = x[..., : x.shape[-1] // 2]     # 前半: [x₀, x₁, ..., x₆₃]
    x2 = x[..., x.shape[-1] // 2 :]     # 后半: [x₆₄, x₆₅, ..., x₁₂₇]
    return torch.cat((-x2, x1), dim=-1) # [-x₆₄, ..., -x₁₂₇, x₀, ..., x₆₃]

# 旋转公式（等价于矩阵乘法，但更高效）:
x_rotated = x * cos + rotate_half(x) * sin
```

> ✅ **等价性**：两种配对方式在数学上完全等价，仅维度排列顺序不同。

---

#### Step 5：应用到 Q 和 K

在 Attention 计算中，RoPE **只应用于 Q 和 K，不应用于 V**：

```text
Q_proj ──► Q ──► 应用 RoPE ──┐
                              ├──► Q·Kᵀ ──► Attention Score ──► ...
K_proj ──► K ──► 应用 RoPE ──┘

V_proj ──► V ───────────────────────────────────────────────► ...
                           （V 不需要 RoPE）
```

```python
def apply_rotary_pos_emb(q, k, cos, sin):
    """
    q, k:     (batch, num_heads, seq_len, head_dim)
    cos, sin: (1, 1, seq_len, head_dim)  — 广播到所有 batch 和 head
    """
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed
```

##### 为什么 RoPE 能编码相对位置？

当计算位置 $m$ 的 Q 与位置 $n$ 的 K 的点积时：

$$
\begin{aligned}
Q_m \cdot K_n
&= \big(R(m\theta) \cdot q\big) \cdot \big(R(n\theta) \cdot k\big) \\
&= q \cdot R\big((m - n)\theta\big) \cdot k \quad \leftarrow \text{只依赖相对距离 } (m-n)！
\end{aligned}
$$

旋转矩阵 $R$ 具有正交性：

$$
R(a)^T \cdot R(b) = R(b-a)
$$

因此 Attention Score 自然包含两个 token 之间的相对距离，无需额外计算。

---

##### 完整代码

将以上 5 步串起来：

```python
import torch
import torch.nn as nn

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 1000000.0):
        super().__init__()
        # Step 1: 计算 head_dim 维度上的旋转频率
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids):
        # Step 2: 乘以位置 ID → 每个位置的旋转角度
        freqs = torch.outer(position_ids[0].float(), self.inv_freq)  # (seq_len, head_dim/2)

        # Step 3: 计算 cos/sin
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)  # (1, seq_len, head_dim)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Step 4 & 5: 旋转矩阵乘法，应用到 Q 和 K"""
    cos = cos.unsqueeze(1)  # (1, 1, seq_len, head_dim)
    sin = sin.unsqueeze(1)

    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    q_embed = q * cos + rotate_half(q) * sin   # Step 4: 旋转
    k_embed = k * cos + rotate_half(k) * sin   # Step 5: 应用到 Q 和 K
    return q_embed, k_embed
```

---

#### RoPE 特性总结

| 特性 | 说明 |
|------|------|
| **相对位置** | Q·K 点积自然包含相对距离，无需显式计算 |
| **外推能力** | 理论上可处理训练时未见过的长度 |
| **零参数量** | `inv_freq` 由固定公式计算，无需学习 |
| **计算高效** | 仅需简单的逐元素乘法与加法 |
| **兼容性好** | 可与 Flash Attention 等优化技术结合 |

##### 长上下文扩展

Qwen3 使用 `base=1000000`（而非原始的 `10000`），使低频成分变化更慢，从而支持更长的上下文（40K+ tokens）。这种技术称为 **NTK-aware scaling** 或 **Dynamic NTK**。

