# 从分离式 Chunked Prefill 到 vLLM V1 式统一批

本文记录 MinivLLM2 的一次调度/执行层重构：把"一个 step 要么 prefill、要么 decode"的分离式实现，改造成 vLLM V1 那样**不区分 prefill 与 decode 的统一批（unified batch）**。

---

## 一、问题定位

### 1.1 改造前的实现是"分离式"的

改造起点（`origin/feat_chunk_prefill`）确实实现了 chunked prefill —— 长 prompt 可以切片、跨 step 推进。但它在自己的类 docstring 里就写明了取舍：

> Prefill and decode are still separate steps here (Phase A): a step is either a prefill batch or a decode batch, never a mix.

具体表现为 `schedule()` 返回 `tuple[list[Sequence], bool]`，第二项是 `is_prefill`，且分三个阶段：

```
Phase 1: running 队列里 mid-prefill 的序列  -> 取一个 chunk
Phase 2: waiting 队列里的新 prompt         -> 取一个 chunk
         if scheduled_sequences:
             return scheduled_sequences, True     <-- 硬性早退
Phase 3: running 队列里已完成 prompt 的序列 -> 每个取 1 token（decode）
```

**那句早退是问题的根源**：只要本 step 排到了任何一个 prefill token，Phase 3 就永远不会执行，decode 一个都排不上。

### 1.2 由此产生的四个代价

1. **decode 被 prefill 完全阻塞。** 长 prompt 切成 N 片，就有连续 N 个 step 完全不出 token。ITL（inter-token latency）抖动可能比根本不开 chunked prefill 更差 —— 这把 chunked prefill 最核心的收益反转成了代价。

2. **token budget 严重浪费。** decode step 只用 `batch_size` 个 token（通常几个到几十个），prefill step 才用满 `max_num_batched_tokens`（通常上千）。两者永不混合，意味着绝大多数 step 都在空转 GPU。chunked prefill 在 vLLM 里的立身之本恰恰是"**用 decode token 填满 prefill 剩下的 budget**"。

3. **衍生的复杂度。** Phase 3 从 running 里 popleft 时可能拿到一个 mid-prefill 的序列（它没有采样过 token，不可 decode）。为此不得不打一个"挑受害者抢占"的补丁：

   ```python
   victim = next((s for s in reversed(self.running) if s is not seq), None)
   ```

   这段逻辑存在的唯一理由，就是 running 队列里混着两种"相位"的序列而调度器又必须分开处理它们。

4. **状态空间冗余。** `Context` 同时携带 `is_prefill` 和 `is_chunked_prefill` 两个布尔，attention 因此分裂成三条 kernel 路径；`prepare_prefill` / `prepare_decode` 两套元数据构造各写一遍 slot 计算。

### 1.3 附带发现的一处遗漏

`src/myvllm/models/llama.py` 没有被同步修改。它的 `LlamaDecoderLayer.forward` 仍在自行重建 positions：

```python
if context.is_prefill and context.cu_seqlens_q is not None:
    for i in range(len(cu_seqlens) - 1):
        positions.extend(range(seq_len))   # 每条序列从 0 重新计数
```

这在 chunk 之后是错的：第 N 片的第一个 token 的绝对位置是 `num_computed_tokens`，不是 0，RoPE 会算错。`qwen3.py` 已经改成读 `context.positions`，`llama.py` 被漏掉了。

---

## 二、目标形态

vLLM V1 的做法：

- `schedule()` 只产出 `num_scheduled_tokens: dict[req_id, int]`，**decode 天然就是 1**；
- 单个扁平 batch，携带 `query_start_loc` / `seq_lens` / `slot_mapping` / `positions`；
- 统一 attention；
- `logits_indices = query_start_loc[1:] - 1`；
- 全链路没有任何 prefill/decode 分支。

---

## 三、核心思想：只保留一个状态量

整个改造可以浓缩成一句话：

> **调度器的唯一职责，是让 `Sequence.num_computed_tokens` 逐块追上 `num_tokens`。**

在这个视角下：

| 场景 | 含义 |
|---|---|
| 新 prompt 第一片 | `num_computed_tokens: 0 -> k` |
| prompt 中间片 | `num_computed_tokens: k -> k+m` |
| prompt 最后一片 | `num_computed_tokens` 追到 `num_prompt_tokens` |
| **decode** | `num_computed_tokens += 1` |

decode 不是另一种模式，**它就是"每次追 1 个 token"的特例**。既然如此，相位区分就不是一种简化，而是一种冗余 —— 这是删除它的根本依据。

---

## 四、分层改造

### 4.1 调度层：`scheduler.py`

**新增显式批规格对象**，取代 `(list, bool)` 元组：

```python
@dataclass
class SchedulerOutput:
    seqs: list[Sequence]            # 批内序列，顺序即 forward 的行顺序
    sampled_seqs: list[Sequence]    # 本 step 产出 token 的序列（对齐的唯一真源）
    total_num_tokens: int
    num_prefill_tokens: int         # 仅用于指标
    num_decode_tokens: int          # 仅用于指标
```

`num_prefill_tokens` / `num_decode_tokens` 只服务于可观测性，**下游没有任何代码 branch 在它们上面**。

**三阶段合并为单遍两趟**：

```
Pass 1: 遍历 running（快照迭代）
        num_new = min(seq.num_uncomputed_tokens, remaining_budget)
        -> mid-prefill 序列自然得到一个 chunk
        -> decode 序列自然得到 1
        （同一段代码，不做区分）

Pass 2: 用剩余 budget 从 waiting 录入新 prompt
```

关键点：

- **顺序是 running 先于 waiting。** 这是修复 ITL 的核心 —— 已在生成的序列优先拿到 budget，新 prompt 只吃剩下的。
- **`victim` 补丁消失了。** mid-prefill 和 decode 在同一个循环里被同一段代码处理，"popleft 拿到不可 decode 的序列"这个情形根本不再存在。
- **快照迭代 `list(self.running)`。** 抢占会 mutate `self.running`，直接迭代 deque 会出问题。同时用 `seq.status is not RUNNING` 跳过本轮已被抢占的受害者。
- **Pass 2 刻意不抢占。** 为了启动一个新 prompt 而驱逐一个正在生成的序列，是拿已完成的工作换未完成的工作。

**抢占策略的两条不变量**（`_pick_victim`）：

```python
protected = {s.seq_id for s in scheduled}   # 已入批的不能抢：会释放批将要写入的块
protected.add(seq.seq_id)                   # 正在扩展的自己不能抢：会丢弃正要延续的进度
```

从 running **尾部**倒序选受害者（最新到达者积累的工作最少）。

还有一条不太显然的防护：**本 step 抢占掉的序列，本 step 不得从 waiting 重新录入**。否则 Pass 1 刚释放的块被 Pass 2 立刻还回去，抢占成了纯粹的空转，而且受害者的 `num_computed_tokens` 已经在出队时被清零 —— 净损失。

**`postprocess` 改为显式对齐**：

```python
# 先对所有 seq 折叠，让 num_computed_tokens 反映刚完成的工作
for seq in batch.seqs:
    seq.num_computed_tokens += seq.num_scheduled_tokens
    seq.num_scheduled_tokens = 0

# 再按 sampled_seqs 显式 zip，长度不匹配直接报错
if len(token_ids) != len(batch.sampled_seqs):
    raise ValueError(...)
for seq, token_id in zip(batch.sampled_seqs, token_ids):
    ...
```

改造前 `prepare_sample` 和 `postprocess` 各自重新遍历 `needs_sampling` 来推导顺序，两处一旦不一致就会**静默地把 token 归给错误的序列**。现在 `sampled_seqs` 是唯一真源，且加了长度断言。

### 4.2 块管理：`block_manager.py`

**删除 `can_append` / `append`。** 统一批下 decode 就是 `num_scheduled_tokens == 1`，此时

```
num_blocks_for_scheduled = ceil((num_computed + 1) / block_size) == ceil(num_tokens / block_size)
```

与 `can_allocate` / `allocate` 的增量语义完全一致。删掉这对方法顺带消灭了那个反复出错的 off-by-one 判定：

```python
if seq.num_tokens % self.block_size == 1:   # 已删除
```

现在只有一个分配入口，prefill chunk 和 decode 共用。

### 4.3 序列状态：`sequence.py`

**新增 `scheduled_token_ids` 访问器**，作为 `prepare_inputs` 获取 input_ids 的唯一途径：

```python
@property
def scheduled_token_ids(self) -> list[int]:
    if self._scheduled_token_ids is not None:   # worker rank：收到的窗口
        return self._scheduled_token_ids
    start = self.num_computed_tokens            # rank 0：切完整列表
    return self.token_ids[start:start + self.num_scheduled_tokens]
```

**重写 TP 序列化**（详见 5.4）：payload 从"token 列表"改为"本 step 窗口"。

`is_prefilling` / `needs_sampling` 保留，但降级为供指标与断言使用，**不再驱动控制流**。

### 4.4 元数据：`utils/context.py`

字段改为 V1 命名，删除全部相位布尔：

```python
@dataclass
class Context:
    query_start_loc: torch.Tensor | None = None   # (num_seqs+1,) 本 step query 累积偏移
    seq_lens: torch.Tensor | None = None          # (num_seqs,) 含本片的已缓存总长
    max_query_len: int = 0                        # == 1 <=> 整批单 token
    max_seq_len: int = 0
    slot_mapping: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    positions: torch.Tensor | None = None         # 绝对位置，跨片 RoPE 正确
    logits_indices: torch.Tensor | None = None
```

删掉的：`is_prefill`、`is_chunked_prefill`、`cu_seqlens_k`（统一 kernel 只需 per-seq 的 `seq_lens`，累积形式无用）。

`set_context` 改为**纯关键字参数**。改造前它把位置参数直接转发给 `Context(...)`，加字段或调顺序会静默错位赋值 —— 这类 bug 极难定位。

### 4.5 执行层：`model_runner.py`

`prepare_prefill` / `prepare_decode` 合并为唯一的 `prepare_inputs(batch)`：

```python
for seq in batch.seqs:
    start = seq.num_computed_tokens
    end   = start + seq.num_scheduled_tokens

    input_ids.extend(seq.scheduled_token_ids)
    positions.extend(range(start, end))      # 绝对位置
    query_lens.append(seq.num_scheduled_tokens)
    seq_lens.append(end)                     # 本片可见的全部 key
    query_start_loc.append(query_start_loc[-1] + seq.num_scheduled_tokens)

    if seq.seq_id in sampled_seq_ids:
        logits_indices.append(query_start_loc[-1] - 1)

    for pos in range(start, end):            # 一个公式覆盖两种情形
        block_id = seq.block_table[pos // self.block_size]
        slot_mappings.append(block_id * self.block_size + pos % self.block_size)
```

对比改造前 `prepare_decode` 里的 slot 计算：

```python
slot_mappings.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
```

这是同一件事的第二种写法，两处必须保持一致 —— 现在只剩一处。

`block_tables` 改为**无条件构造**：统一路径始终从 cache 读 K/V，第一片也需要映射。

`prepare_sample` 改为由 `batch.sampled_seqs` 驱动，与 `logits_indices` 逐行对齐。

### 4.6 Attention：`layers/attention.py`

三条 kernel 路径收敛为两条：

```python
if context.max_query_len == 1:
    o = paged_attention_decode(...)      # 快路径：整批单 token
else:
    o = unified_paged_attention(...)     # 统一路径
```

**两条路径都只从 paged cache 读 K/V**（`store_kvcache` 刚把本片写进去）。这正是单一路径能对任意混合批成立的原因：传进 forward 的 K/V 只是当前 step 的切片，从来不是完整历史。

删除的：

- `flash_attention_prefill` / `flash_attention_varlen_kernel` —— 用 `cu_seqlens_q` 同时索引 K/V，只能注意到本次 forward 传入的 token。prompt 一旦切分即产生**错误结果**。统一批下它永远不该被走到，留着就是定时炸弹。
- `_can_use_flash_attn` 及可选 flash-attn 分支 —— flash-attn 不是 `pyproject.toml` 的声明依赖，主分支从未有过该路径。

### 4.7 模型层

`qwen3.py`（沿用）与 `llama.py`（本次补上）统一改为读 `context.positions`：

```python
positions = context.positions
if positions is None:
    raise ValueError("context.positions is not set; ModelRunner.prepare_inputs must populate it")
```

这同时消除了一个隐藏瓶颈：改造前每个 decoder layer 都执行 `context.cu_seqlens_q.cpu().tolist()`，Qwen3-0.6B 有 28 层，即**每 step 28 次 device→host 同步**。

`embedding_head.py` 的 `ParallelLMHead.forward` 去掉 `is_prefill` 门控，无条件按 `logits_indices` 取行（为 None 视为全取，兼容 graph 捕获期）。

### 4.8 引擎：`llm_engine.py`

`step()` 返回 `(finished, SchedulerOutput)`，不再返回 `is_prefill`。日志改为单行同时上报两类 token：

```
24 tokens (23 prefill + 1 decode) over 3 seqs, 175.8 tokens/sec
```

按相位二选一地打印，恰好会掩盖这次设计所要创造的重叠。

---

## 五、几个关键技术判断

### 5.1 统一 kernel 不需要新写

这是本次改造最大的成本节省项。改造起点已有的 `flash_attention_paged_prefill_kernel` 其实**已经是一个合格的统一 kernel**：

- Q 按 `cu_seqlens_q` 做 varlen 分块；
- K/V 逐 token 经 block_table 从 paged cache gather（`logical_block = offs_n // block_size`，无效 lane park 到 block 0 以保证地址合法）；
- causal mask 用**绝对位置**表达：

  ```python
  q_pos_offset = seqlen_k - seqlen_q
  q_abs = q_pos_offset + offs_m
  causal = q_abs[:, None] >= offs_n[None, :]
  ```

由于 `q_pos_offset` 由 `seqlen_k - seqlen_q` 推出，每条序列的 `seqlen_q` 可以互不相同、**包括等于 1**。混合批开箱即用。

所以本次**没有新写任何 kernel**，只把它重命名为 `unified_paged_attention_kernel`，并把文档从"prefill 专用"改成"统一路径"以反映真实职责。

### 5.2 `max_query_len == 1` 不是相位分支

有人会问：保留一条 decode 快路径，是不是把 `is_prefill` 换了个名字？

不是。区别在于：

- `is_prefill` 是**调度器赋予的语义标签**，下游必须理解"这批是什么"；
- `max_query_len` 是**从批本身派生的形状标量**，调度器完全不需要知道它的存在。

选快路径的理由纯粹是 kernel 效率：用 `BLOCK_M=32` 的 tile 去算 1 个 query，31/32 的 lane 是浪费。语义上 `unified_paged_attention` 对单 token 行同样正确 —— 这一点被"每片 1 token"的极端测试反向验证了（见 6.2）。

### 5.3 CUDA Graph 的条件与一处越界写

按既定取舍，**只有纯 decode 批**（`num_tokens == num_seqs`，等价于全部 `num_scheduled_tokens == 1`）才 replay graph，混批走 eager。

改造过程中发现原 graph 代码有一处会**越界污染 KV cache**：

```python
vars['slot_mapping'][:bs].fill_(-1)   # 错：只填了前 bs 行
```

graph 是按 padded batch size 捕获的，其 `store_kvcache` launch 覆盖**全部**捕获行。padding 行保留上一次 replay 的 slot 值，于是会把本次的垃圾 K/V 写进那些 slot —— 而那些 slot 属于别的活跃序列。修正为填满整个 buffer，`-1` 让 kernel 跳过：

```python
vars['slot_mapping'].fill_(-1)
vars['slot_mapping'][:bs].copy_(context.slot_mapping)
```

### 5.4 TP 序列化必须携带窗口

改造前的 payload 策略是"prefill 传全量 token，decode 传一个 token"，由 `num_completion_tokens == 0` 选择。统一批下这个前提不成立：

- 窗口起点变成了 `num_computed_tokens`，worker 若只拿到 `[last_token]`，切 `token_ids[start:end]` 会得到**空窗口**，序列的输入被静默丢弃；
- 一个序列可以同时"mid-prefill"且"已有输出 token"（被抢占后重算），旧判据无法表达这种状态。

改为直接传本 step 窗口：

```python
def __getstate__(self):
    return (self.seq_id, self.num_tokens, self.num_prompt_tokens,
            self.num_computed_tokens, self.num_scheduled_tokens,
            self.block_table, self.scheduled_token_ids)
```

附带收益：消息大小从「最长 prompt」降到「token budget」。

### 5.5 warmup 与 KV cache 的循环依赖

统一路径必须从 paged cache 读 K/V，但 `warmup_model()` 在 `allocate_kv_cache()` **之前**运行 —— 而 cache 的大小又要靠 warmup 报告的峰值内存来定。这是个循环依赖，改造后第一次跑 `main.py` 直接 illegal memory access。

解法：把 cache 安装逻辑抽成 `_install_kv_cache(num_blocks)`，warmup 期间临时装一个刚够本批用的小 cache，用完立刻卸载：

```python
warmup_cache = self._install_kv_cache(batch_size * blocks_per_seq)
try:
    self.run(SchedulerOutput(...))
finally:
    self._install_kv_cache(0)
    del warmup_cache
```

同时修正 warmup 的合成 block_table：原代码给每条序列都发 `range(seq.num_blocks)`，**块是重叠的**。改造前 slot_mapping 只用于写不用于读，所以没暴露；统一路径要把 K/V 读回来，重叠会让序列读到彼此的 key。改为按序列错开分配。

### 5.6 prefix cache 不得为半算块发布 hash

`_allocate_with_prefix_cache` 用 `seq.block(i)` 取块内容算 hash。chunk 边界可能落在块中间，此时 `seq.block(i)` 仍会返回一个**满块**切片（prompt 确实延续到那里），于是为**尚未计算过 KV** 的块注册了哈希 —— 后续序列可能"命中"它并读到未初始化的 cache。

修正为按本 step 实际覆盖到的 token 判断块是否完整：

```python
covered_tokens = seq.num_computed_tokens + seq.num_scheduled_tokens
is_complete = (i + 1) * self.block_size <= covered_tokens
h = self.compute_hash(...) if len(token_ids) == self.block_size and is_complete else -1
```

---

## 六、验证

### 6.1 单元测试

`tests/test_scheduler.py` 从 10 项扩到 18 项，全部通过。断言从 `assert is_prefill` 改为断言 `num_scheduled_tokens` 的构成。新增覆盖：

- **混批**：1 条 mid-prefill + 2 条 decode 出现在同一个 `SchedulerOutput` 中，且 chunk 吸收剩余 budget；
- **多片推进**：长 prompt 被切成多片，`num_computed_tokens` 单调递增至 `num_prompt_tokens`，中间片不采样；
- **抢占**：受害者不是正在扩展的序列本身、`reset_computed` 生效、序列总数守恒；
- **budget 上界**：`total_num_tokens <= max_num_batched_tokens`；
- **采样对齐**：sampler 输出长度与 `sampled_seqs` 不匹配时报错而非静默错配；
- **TP 序列化**：窗口正确往返，含单 token 退化情形。

### 6.2 端到端等价性

思路：用极小 temperature（`1e-4`）让 softmax 近似 one-hot，使 Gumbel 噪声无法改变 argmax，从而获得确定性解码。（不能用固定随机种子，因为不同模式下 sampler 的调用次数不同。）

在 Qwen3-0.6B 上对比四种配置，**生成的 token id 序列逐 token 完全一致**：

| 配置 | 说明 |
|---|---|
| 整段 prefill | `long_prefill_token_threshold=0` |
| 13-token 分片 | 触发多片 + 混批 |
| **1-token 分片** | 极端情形，反向验证 5.2 的论断 |
| 分片 + CUDA Graph | `enforce_eager=False` |

### 6.3 混批确实发生了

```
39 tokens (39 prefill + 0 decode) over 3 seqs
28 tokens (28 prefill + 0 decode) over 3 seqs
24 tokens (23 prefill + 1 decode) over 3 seqs   <-- 旧实现结构上不可能产生
3 tokens  (0 prefill + 3 decode)  over 3 seqs
```

第三行是改造成功的直接证据：一个 prefill chunk 与一个 decode token 共处一批。在改造前的实现里，Phase 2 后的早退保证了这一行永远不会出现。

---

## 七、性能与复杂度

- `schedule()`：单遍 `O(len(running) + len(waiting))`，抢占为摊还操作。比改造前少一遍 running 遍历。
- `prepare_inputs`：`O(total_scheduled_tokens)` 的 Python 循环构造 slot_mapping/positions，与改造前同阶；沿用 `pin_memory=True` + `.cuda(non_blocking=True)`，不新增同步点。
- **已消除的隐藏瓶颈**：每层一次的 `cu_seqlens_q.cpu().tolist()`（Qwen3-0.6B 每 step 28 次 device→host 同步）。
- **接受的损失**：混批走 eager，丢失 decode 的 CUDA Graph 收益。由于纯 decode 批仍占多数 step，且换来 budget 打满，整体为正收益。

---

## 八、保留的开关与遗留事项

**保留的开关**（便于 A/B 与二分定位）：

- `enable_chunked_prefill`：关闭时退化为"整段 prompt 一次排完"，但**仍走统一批路径**，不存在第二套代码；
- `long_prefill_token_threshold`：单序列每 step 的 prefill token 上限，0 表示不限。避免一个长 prompt 吃掉全部 budget 而饿死后面的请求。

**遗留事项**：

1. `main_llama32.py` 未能端到端验证 —— Llama-3.2-1B 是 gated repo 且本地只有 Qwen3-0.6B。`llama.py` 的改动与 `qwen3.py` 完全对称，仅做了静态校验。
2. 跨序列 prefix cache 复用仍禁用（`_deallocate_block` 清空 `token_ids`）。kernel 层面的障碍已经不存在了 —— 统一路径经 block_table 读 K/V 并携带绝对位置，正是 prefix cache 命中所需。开启它现在是纯粹的 bookkeeping 工作（保留 token_ids、跨序列管理 ref_count 与 copy-on-write），建议独立验证。
3. 混批的 CUDA Graph 支持（按 padded token 数分档捕获）未做，是明确的后续优化项。

---

## 附：改造前后对照

```mermaid
graph TD
    subgraph Before["改造前：一个 step 只能是一种"]
        B1["schedule()"] --> B2{"有 prefill token?"}
        B2 -- "是" --> B3["return seqs, is_prefill=True<br/>decode 全部饿死本轮"]
        B2 -- "否" --> B4["Phase 3: 每序列 1 token<br/>return seqs, is_prefill=False"]
        B3 --> B5["prepare_prefill"]
        B4 --> B6["prepare_decode"]
        B5 --> B7["3 条 attention 分支"]
        B6 --> B7
    end
```

```mermaid
graph TD
    subgraph After["改造后：统一批"]
        A1["schedule()"] --> A2["Pass 1: running<br/>num_new = min(uncomputed, budget)<br/>chunk 与 decode 同一段代码"]
        A2 --> A3["Pass 2: waiting 吃剩余 budget"]
        A3 --> A4["SchedulerOutput<br/>seqs / sampled_seqs / 各类 token 计数"]
        A4 --> A5["prepare_inputs 单一入口"]
        A5 --> A6{"max_query_len == 1?"}
        A6 -- "是（纯 decode）" --> A7["CUDA Graph +<br/>paged_attention_decode"]
        A6 -- "否（混批/纯 prefill）" --> A8["eager +<br/>unified_paged_attention"]
        A7 --> A9["LM head 按 logits_indices 取行"]
        A8 --> A9
        A9 --> A10["postprocess: 折叠 num_computed_tokens<br/>按 sampled_seqs 显式 zip"]
    end
```

数据流的单一状态量是 `Sequence.num_computed_tokens`。调度器只负责让它追上 `num_tokens`，decode 只是"每次追 1 个"的特例 —— 这就是相位区分可以被彻底删除的根本原因。
