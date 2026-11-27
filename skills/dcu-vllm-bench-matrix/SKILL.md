---
name: dcu-vllm-bench-matrix
description: 在 Hygon DCU（DTK 26.x + vLLM）上对一个大模型做「多并行方案 × 多并发」的 serving 压测对比，产出服务可用性检查与吞吐/TTFT/TPOT 数据。当用户要求「不同并行方案推理测试」「给压测结果」「TP2/TP4/TP8 哪个划算」「多实例并行吞吐」「服务是否正常」时使用。核心产物是一张按每卡吞吐归一化的选型表，而不是绝对峰值。
agent_created: true
---

# dcu-vllm-bench-matrix —— 多并行方案 serving 压测

## 为什么需要这套流程

同一张 8 卡机器，并行方案选错会让吞吐差 3 倍以上。对 **MoE 模型（激活参数远小于总参数）**，单纯加大 TP 几乎没有收益，甚至完全浪费卡：

实测（Qwen3-VL-30B-A3B BF16，128 专家 / 每 token 选 8，单卡 63 GB）：

| 方案 | 8 卡整机吞吐(c=32) | 每卡 tok/s | 相对 1×TP8 |
|---|---|---|---|
| 1×TP8 | 1279 tok/s | 160 | 1.00× |
| 2×TP4 | 2535 tok/s | 317 | 1.98× |
| 4×TP2 | 4466 tok/s | **558** | **3.49×** |

结论：**能多实例就多实例，别堆 TP**。每卡效率随 TP 升高急剧下降（TP2 571 → TP4 323 → TP8 160）。

## 测试矩阵（默认）

| 方案 | TP | EP | 实例 | 卡 |
|---|---|---|---|---|
| tp2x1 | 2 | 关 | 1 | 2 |
| tp4x1 | 4 | 关 | 1 | 4 |
| tp8x1 | 8 | 关 | 1 | 8 |
| tp4ep1x1 | 4 | 开 | 1 | 4 |
| tp4x2 | 4 | 关 | 2 | 8 |
| tp2x4 | 2 | 关 | 4 | 8 |

TP1 一般不测：BF16 30B 权重约 60 GB，超过单卡 63 GB 上限，无 KV cache 空间。要不要测 TP1 先算 `权重字节 = 参数量 × 2`。

## 步骤

**0｜前置**

```bash
docker exec -it <ctr> bash
for d in /sys/class/drm/card[1-8]/device; do
  echo "$d used=$(($(cat $d/mem_info_vram_used)/1024/1024))MB / total=$(($(cat $d/mem_info_vram_total)/1024/1024/1024))GB"
done
```

厂商卡编号常从 `card1` 起（`card0` 是显示控制器），按 `vendor == 0x1d94` 枚举才可靠。空闲基线约 2 MB。

**1｜跑编排脚本**（`scripts/bench_matrix.py`，在容器内执行）

```bash
export VLLM_USE_FUSED_RMS_ROPE=0          # DCU vLLM 分支必须，否则起不来
export BENCH_MODEL=/path/to/model
export BENCH_IMAGE=/path/to/test.png      # 可选，需含已知答案的图

python3 bench_matrix.py --config tp4x1 --outdir ./tp4x1 \
  --num-prompts 32 --output-len 48 --input-len 1024 --concurrency "1,8,32"
```

脚本会：起 server（按配置设 `ROCR_VISIBLE_DEVICES`）→ 等 `/health` → 4 项健康检查 → `vllm bench serve` → 关停 server，结果落 `summary.json`。

先跑一遍 `--health-only` 验证服务能起来，再跑全量，省时间。

**2｜健康检查（4 项）**

`/health` = 200；`/v1/models` 含预期名；文本 chat 有语义正确答案；图文 chat 答案与测试图一致。
图文建议用 **base64 内联**（`data:image/png;base64,...`），绕开 `--allowed-local-media-path` 限制。

**3｜判读**

| 指标 | 用途 |
|---|---|
| `output_throughput` | 整机产能 |
| `output_throughput / 卡数` | **选型核心**，决定性价比 |
| `mean_ttft_ms` | 首 token，受排队影响；c 越大越高是正常排队，不是 bug |
| `mean_tpot_ms` / `itl` | 单请求流畅度 |
| 首次请求耗时 | 各实例的惰性开销（15~40 s），**不是稳态**，别当性能 |

## 关键坑

1. **不要加 `--enforce-eager`**。关掉 CUDA Graph 会损失约 4 倍吞吐（同 TP4 单请求：11.8 → 51 tok/s）。功能验收可以用 eager，压测必须用默认图模式。
2. **`c=1` 时控制 `num-prompts`**。单请求约 17~25 ms/token，32 条 × 48 token 已需 1 分钟；输出给到 256 会跑十几分钟。
3. **`--request-rate inf` + `--max-concurrency`** 才是该并发下的峰值吞吐；默认 request-rate 会按泊松分布限速，测的是另一回事。
4. **`--ignore-eos`** 保证输出长度固定，否则不同方案因 EOS 位置不同不可比。
5. **多实例要并发压测再求和**，串行测会低估主机侧争用。实测 4×TP2 聚合基本线性，说明按卡划分后无干扰。
6. 量化/前缀缓存/PD 分离都没开时，数字只代表**功能基线的相对比较**，不能当该模型最优性能对外承诺。
7. **`--max-num-seqs` 必须 ≥ 最大压测并发**，否则 c=32 是被服务端限流而不是被显存限制，测出来的数字没有意义。
8. **停服务用 `lsof`，别用 `ss`**。DCU 官方镜像里通常**没有 iproute2**，`ss -lptn` 不存在，
   网上的停止脚本照抄会静默失效（pid 取空 → 什么都不杀 → 你以为停了其实还在占卡）：
   ```bash
   pids=$(lsof -ti tcp:$port -sTCP:LISTEN) && kill -TERM $pids
   ```
   杀监听端口的父进程即可，SIGTERM 会连带关掉全部 worker（实测 4 实例停止后进程数归 0、显存回 2 MB/卡）。
   不要用 `pkill -f "vllm serve"`，会误杀同机其它人/其它方案的实例。
9. **写进文档的命令必须原样跑一遍再交付**。本次初版文档的停止命令就踩了第 8 条的坑，
   是实机验证时才发现。验证方法：从文档里 regex 抽出 bash 代码块 → 存成 .sh → 上传执行 →
   对照 /health 与显存回落。顺带注意：Windows 上 `Path.write_text` 会写成 CRLF，
   上传到 Linux 执行会报 `syntax error near unexpected token`，抽块后要 `.replace("\r","")`。
10. **多实例设 `--host 127.0.0.1` 只适合压测**；对外提供服务改 `0.0.0.0` 并配访问控制。
11. **`--random-range-ratio` 要填 `0.0` 不是 `1.0`**。想「每条请求长度完全一致」时直觉会填 1.0，
    但 vLLM 会直接抛
    `ValueError: --random-input-len is too small: ... the minimum possible total input tokens (prefix + sampled) is 0`。
    语义是「长度在 `[(1-r)*len, len]` 区间内采样」，`r=1.0` 下界算成 0 触发校验失败；`r=0.0` 才是定长。
12. **`openai-chat` 后端要显式给 `--endpoint /v1/chat/completions`**。新版 vLLM 解析前的 Namespace
    打印里 endpoint 仍显示默认 `/v1/completions`，容易误判；显式传参最稳。chat 模板 / reasoning parser
    的开销相对 decode 可忽略，但比 completions 更贴近真实流量，选它压测更可信。
13. **自己写流式压测客户端时，绝不能用 SSE chunk 个数当 token 数**。vLLM 会把一个 decode step 产出的
    多个 token 合进同一个 chunk（MTP k=3 时实测约 2.4 个/chunk），按 chunk 计数会把 tok_s 算高约 5 倍
    （实测 471 vs 89 tok/s），t30/t50 也会整体后移。
    正确做法：请求体加 `"return_token_ids": true`，**`token_ids` 在 `choice` 层（不在 `delta` 里）**，
    `len(choice["token_ids"])` 才是该 chunk 的精确 token 数；最终条数仍以 `usage.completion_tokens` 为准。
    另外注意本版 vLLM 思考段字段名是 `delta.reasoning`，不是 `reasoning_content`。
14. **阶梯压测必须加「运行级 nonce」+ 预热**，否则 c=1 会假得很离谱：
    - 种子固定 → 两次运行的 prompt 完全相同 → 全量命中 prefix cache，实测 TTFT 从 873ms 掉到 125ms；
    - 服务刚起来第一次请求带 JIT / CUDA graph 编译开销，实测 TTFT 12.5s（真值 ~0.75s）。
    做法：prompt 里塞 `[run:<timestamp> req:<random>]` 前缀打散 + 正式阶梯前串行预热 3 次。
15. **跨机对比必须锁死「工作负载三件套」：`enable_thinking` 开关、system/user 文案、`ignore_eos`。
    任何一样不同，tok_s 能差 40% 以上，比两台机器的真实差异大一个量级。**
    实测教训：同一台 8 卡 BW1000 上，思考开 + 通用 prompt → c=1 tok_s 73.5；
    思考关（`chat_template_kwargs:{"enable_thinking":false}`）+ 高度重复的写作文案 → 113.1（+54%）。
    原因是 MTP 投机解码的接受率强依赖输出文本可预测性，思考文本接受率低。
    当时据此下了「单卡算力只有对方一半」的错误结论，换成同脚本后两机 c=2~20 只差 TTFT −0.6% /
    tok_s −3.8% / level_s +2.1%，其实是等价的。**换参数前先在单机做 A/B，再谈跨机。**
16. **`--max-num-seqs` 在压测档位没摸到 KV 上限时完全不起作用**。四实例 KV cache 都是
    2,124,977 tokens（262k 上下文 8.1x），c≤20 时新版默认值根本不绑定，加 `--max-num-seqs 64`
    前后数字一样。要验证这个参数必须把并发压到 ≥64，并先算清 kv_cache_tokens / (in+out)。
17. **「并发 c + 请求数 N」是闭环保压，不是齐发**。看到表里 c=1 配 50 条请求，含义是
    1 个在途、跑完补一条；用 StartGate 让 N 条同时发就全错了（实测 c=1 时 50 条并发跑，
    出现 duration 10.8s 却报 E2E 10.5s 的自相矛盾）。正确：`asyncio.Semaphore(c)` 包住单请求，
    一共起 N 个 worker。齐发只适合 N == c 的「一次性突发」型脚本。
18. **造缓存率（hit80）时，绝不能在 system 提示里放逐请求唯一的 nonce**。
    前缀缓存的匹配是从第 0 个 token 开始的：system 里一放 `req0001`，前缀立刻分叉，
    cache 命中率归零，hit80 会变成 hit0 的重复跑（实测两列数字几乎一样，白跑 40 分钟）。
    正确：hit80 的 system 整档完全一致，唯一性只放在尾部那 20%；
    hit0 才需要在 system 里放唯一 nonce 以保证「一个 token 都不命中」。
    **验证手段**：连发 2~3 条共享前缀请求看 TTFT 是否骤降（实测 3173ms → 1073ms 即命中生效），
    或读 `/metrics` 的 `vllm:gpu_prefix_cache_hit_rate`。别只看聚合数字就交表。

## 交付形态建议

单机 8 卡推荐 **4×TP2 + 上层负载均衡**（nginx / sglang-router 轮询），而不是 1×TP8。既拿最高吞吐，也让单实例故障不整机不可用。
