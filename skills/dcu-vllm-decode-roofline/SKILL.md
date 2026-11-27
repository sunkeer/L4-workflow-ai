---
name: dcu-vllm-decode-roofline
description: 在 Hygon DCU / 任意单卡 vLLM 投机解码服务上做 decode 性能归因与优化决策。当用户说「decode 还能怎么优化」「profile 出瓶颈了但不知道值不值得调 kernel」「怎么定位每个算子耗时」「TPOT 降不下去」「Cmax 提不上去」，或已经拿到 torch profiler trace 却要先判断「kernel 还有多少可压空间」时使用。核心产物是「屋顶线 + 每步字节账本 + kernel 归因表」，用它决定该改 kernel 还是该减字节。
agent_created: true
---

# dcu-vllm-decode-roofline —— decode 屋顶线与算子归因

## 这个 skill 解决的问题

小 batch decode 是**权重流式**问题：每步要把整个模型的权重从 HBM 搬到片上。所以
「GEMM 占用 profile 70%」几乎必然成立，但它**不等于「GEMM 低效」**。没有屋顶线就调 tile，
大概率浪费一整轮实验。

判据只有一句：**测出每步流量 ÷ 实测带宽 = 纯流式下界；实测 GEMM 时间 / 下界 = 效率。**
效率已经 >75% 就别调 kernel 了，去减字节。

## 步骤 1｜量设备峰值带宽（5 分钟，必须先做）

```python
import torch
def timed(fn, reps=5):
    for _ in range(2): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / reps

x = torch.ones(8 * 2**30 // 2, dtype=torch.bfloat16, device="cuda")
read_gbps = 8 / (timed(lambda: x.sum()) / 1000)          # 只读
del x; torch.cuda.empty_cache()
a = torch.ones(4 * 2**30 // 2, dtype=torch.bfloat16, device="cuda")
b = torch.empty_like(a)
copy_gbps = 8 / (timed(lambda: b.copy_(a)) / 1000)      # 读+写
```

**取 `copy` 的那个值作峰值**（GEMM 是读权重 + 写输出，最接近 copy）。
实测参考：Hygon BW1000 单卡 = **1264 GB/s**（copy）/ 1074 GB/s（只读 reduction）。
注意只读 `sum()` 会因为 reduction kernel 本身不完美而低估 15%。

## 步骤 2｜建每步字节账本（读 safetensors header，不加载权重）

```python
import json, struct
from pathlib import Path
from collections import defaultdict
MD = Path(model_dir)
idx = json.load(open(MD / "model.safetensors.index.json"))
meta = {}
for sh in sorted(set(idx["weight_map"].values())):
    with open(MD / sh, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    for name, info in hdr.items():
        if name != "__metadata__":
            meta[name] = (info["dtype"], info["shape"],
                          info["data_offsets"][1] - info["data_offsets"][0])
```

按模块名分桶（`gate_proj / up_proj / down_proj / in_proj_qkv / in_proj_z / out_proj /
qkv_proj / o_proj / lm_head / embed_tokens / mtp / visual`），得到每层字节。

**关键：别忘了乘「每步调用次数」，而且要算上被重复读的权重。**
投机解码的典型陷阱：

| 项 | 每步倍数 |
|---|---|
| target 主干 | 1 |
| target lm_head | 1（verify 的 M=k+1 个子词一次算完） |
| **draft 主干** | **k**（k 个 draft token 顺序生成） |
| **draft lm_head** | **k**（共享 target lm_head 时，同一份权重被读 k 次） |

## 步骤 3｜核对：效率 > 75% 就换方向

```text
下界_ms = 每步字节_GiB × 1.0737 / 峰值_GBps × 1000
效率    = 下界_ms / 实测_GEMM_ms_per_step
```

实测 GEMM 时间从 trace 的 decode 窗口统计（见步骤 4），**必须按 decode 迭代数归一化**，
不能直接拿整段 trace 的总和（会混进 prefill）。

## 步骤 4｜算子在 decode 步内的精确归因（不用插桩）

顺序：**先直方图，后插桩**。

1. 从 trace 取所有 `cat == "kernel"` 的事件，按 `name` 聚合，画出**时长直方图**。
2. 拿真实 shape 做微基准（`torch.mm` / `lightop.gemm_ops.*`），拿到「kernel 名 → 单次时长」。
3. 用「调用数 ÷ 每步次数 = 迭代数」反解，再对上的就是它。

```python
kernels = [e for e in ev if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
per = defaultdict(list)
for e in kernels: per[e["name"]].append(e["dur"])
# 直方图：同名 kernel 的时长往往明显双峰 = 两个不同来源混在一个名字里
```

**双峰是信号，不是噪声。** 实测案例：`BBH_MT32x16x4` 共 2044 次，
1920 次在 0–50 µs（小 GEMM，48 层 × 40 步）、124 次在 ~1950 µs（draft lm_head，3/步）——
一眼分开，比插桩便宜得多，也不改数值路径。

判迭代数的小技巧：找一个「每层一次」的 kernel 当计数器，
例如 GDN 模型的 `_causal_conv1d_update_kernel` → `iters = calls / 层数`。

## 步骤 5｜选优化方向（按收益排序）

| 方向 | 何时选 | 典型收益 |
|---|---|---|
| **减少被重复读的权重字节** | draft/k 次重复读大权重 | 最大，常 5–10% 步时 |
| 降低大 BF16 张量的精度（如 lm_head） | 权重被 ignore 列表排除量化 | 每次调用省 ~45% |
| 合并跨层小 GEMM | 单次 <50 µs 却每层一次 | 1–2 ms/步 |
| 调 tile / backend | 仅当效率 < 60% | 否则 <3% |
| GDN / attention 融合 | GEMM 已贴线后的第二瓶颈 | 视模型 |

## 步骤 6｜免费优化：只降「提议」的精度

投机解码里存在一类**分布等价**的改动：只影响 draft 的提议分布，不影响 target 的验证。
vLLM 的拒绝采样保证输出分布等于 target 分布，所以：

- **draft 路径降精度 = 输出分布严格不变**，只会让接受率 α 变动；
- **target 路径降精度 = 真改采样分布**，必须过精度闸。

因此优先做 draft 侧。实测：把 draft 的 lm_head 从 BF16 换成 W8A8 channelwise INT8，
C=4 TPOT 21.03 → 19.63 ms，α 1.995 vs 基线 2.01 基本不变——**白拿**。

## 实施要点（运行时量化大权重的正确姿势）

被 `ignore` 列表排除的层（典型 `re:.*lm_head.*`）在磁盘上是 BF16，改 checkpoint 代价高。
改用**运行时一次性量化 + 缓存**：

1. 分块量化（如每 8192 行一块），否则 `weight.float().abs().amax(...)` 会瞬时申请
   `N×K×4` 字节（248320×5120×4 ≈ 4.7 GB）直接 OOM；
2. 激活侧 per-token 对称量化，走与已有量化层**同一个** GEMM 入口
   （如 `hipblaslt_w8a8_channelwise_gemm`），这样能被 CUDA Graph 捕获；
3. **环境变量门控**（`off|draft|all`），默认 off 时行为完全不变；
4. 全路径 try/except 兜底回原实现，失败只 warning 一次；
5. 首次量化会发生在 profiling/warmup run（早于 graph capture），必须确保那时已完成缓存，
   否则会在 capture 期间做 host 侧大分配而崩。

## 坑

1. **trace 里 `cpu_op` 名字是 aten 级**（`aten::mm`），拿不到层名；靠 correlation 也只能到
   op 类型。归因靠「kernel 名 + 次数 + 时长」，不要指望 cpu_op。
2. **decode 窗口必须自己切**：用 prefill 特征 kernel（`flash_fwd_splitkv`、
   `chunk_gated_delta_rule_fwd` 等）的最后一个出现位置作为 decode 起点。
3. **别用 `get_top_tokens` / local argmax 去省 lm_head**：argmax 只省了 logits 的搬运，
   GEMM 的权重流式一分不少，实测无收益。
4. **`str.replace` 打补丁要防「包含陷阱」**：缩进敏感的锚点前加 `\n`，
   否则第二次替换会命中刚插入块里嵌套的同名行；`ast.parse` 必须在写盘之前。
5. 压测必须固定 prepared cache、warmups=2、same num_prompts，否则 TPOT 差 0.5ms 就够
   让你误判一个优化有效/无效。
