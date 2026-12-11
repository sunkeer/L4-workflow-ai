# L4-workflow-ai 工具详解

本文件是仓库 `L4-workflow-ai` 各 skill 的**详细文档**：工具作用、上线时间、复用方式、目录结构与坑点。
Skill 索引与快速跳转见仓库根目录 [README.md](README.md)。

---

## 上线工具：feishu-doc-write（飞书文档程序化写入）

### 工具作用
把结构化内容（复现步骤、Bug 记录、性能对比表、实验报告）**可靠地写入飞书（Lark）wiki / 文档**。
核心解决两类痛点：

1. **长内容写入飞书总是被 shell 转义搞崩** —— 本工具固定「内容写进 `.xml` 文件 → 用 `lark-cli --content @file` 追加」这条最稳路径，规避中文引号 / `&` / `<` / 反斜杠 / heredoc 带来的转义灾难。
2. **团队知识沉淀自动化** —— 复现跑完、Bug 修完、对比出结果，直接用脚本把结论追加进指定飞书文档，无需手工粘贴；并支持「先写框架、跑完回填结果」的分阶段写法。

典型用例：把一次模型性能复现（配置、步骤、遇到的坑、对比表）落盘成团队可查阅的飞书 wiki。

### 上线时间
- **2026-09-08**（首次提交，含 `feishu-doc-write` skill 与本文档）

### 复用方式

#### 方式 A：作为 WorkBuddy skill 使用（推荐）
1. 把本仓库 `skills/feishu-doc-write/` 放入 WorkBuddy 的 skill 目录（用户级 `~/.workbuddy/skills/` 或项目级 `.workbuddy/skills/`）。
2. 在对话中让 Agent 调用该 skill，例如：
   > 「把这次 DiT4DiT 复现的步骤和性能对比写进飞书文档 <URL>」
3. skill 会自动走：读取文档结构 → 用飞书 XML 块格式生成内容文件 → `lark-cli` 追加/覆盖 → 回填校验。

#### 方式 B：直接命令行使用（无需 skill 框架）
前置：WorkBuddy 已连接飞书连接器，`lark-cli` 可用（若不在 PATH，用绝对路径
`$HOME/.workbuddy/binaries/node/cli-connector-packages/lark-cli`）。

```bash
LARK="$(command -v lark-cli || echo "$HOME/.workbuddy/binaries/node/cli-connector-packages/lark-cli")"

# 1) 读取现有文档结构（可选）
"$LARK" docs +fetch --doc "<DOC_URL>" --doc-format markdown --detail simple

# 2) 把要写的内容按飞书 XML 块格式存成文件（参考 skills/feishu-doc-write/assets/template_append.xml）
#    —— 追加时不要带 <title>，从 <h1> 起

# 3) 追加到文档末尾
"$LARK" docs +update --doc "<DOC_URL>" --command append --content @./content.xml

# 4) 校验
"$LARK" docs +fetch --doc "<DOC_URL>" --doc-format markdown --detail simple | head -40
```

> 关键点：`--content` 后面用 `@./content.xml`（读文件），**不要**内联 `--content "..."`。
> 块格式速查见 `skills/feishu-doc-write/references/block_format.md`。

---

## 上线工具二：dcu-vllm-deploy（Hygon DCU 通用 vLLM 推理服务部署）

### 工具作用
在 Hygon DCU（DTK 26.x，如 BW1000）上把**任意 ModelScope/HuggingFace 架构**的 LLM / 多模态模型
通过 vLLM 部署成 OpenAI 兼容推理服务，**模型无关、流程固化**。核心解决三类痛点：

1. **下错模型白费几十 GB 下载** —— 先用 ModelScope 元数据（文件清单 + config.json）与本机 DCU
   显存做匹配计算（权重/TP + 开销 + KV 预算 vs 每卡可用），放不下在下载前就拦住，并给出推荐
   TP / dtype / 满长并发估算。
2. **模型名不完整 / 手工下载易错** —— 短名自动搜索 ModelScope 解析，SDK 断点续传下载到
   `/root/private_data/models/<模型名>`（持久化 PVC，避开容器回收丢数据的坑）。
3. **DCU 上 vLLM 起不来** —— 内置两个必装平台补丁（无 pynvml/amdsmi 导致的平台探测失败 +
   spawn worker 补丁传递不到）与参数化启动模板，规避 `set -u`、`--limit-mm-per-prompt` JSON
   写法等 DCU 特有坑；配套完整坑点手册。

典型用例：`「把 MinerU2.5-Pro 部署到 ssh -p 11360 的 DCU 机器上」` —— skill 自动走
显存评估 → ModelScope 下载 → 补丁 → 启动 → 三层验收（连通/功能/性能）。

### 上线时间
- **2026-09-08**（由 MinerU2.5-Pro vLLM 部署 + PP-OCRv6 路线判定两次实战沉淀抽象）

### 复用方式
```bash
# 1) 同步脚本到 DCU 节点
scp -P <PORT> skills/dcu-vllm-deploy/scripts/* root@<HOST>:/root/vllm_deploy/

# 2) 体检 → 显存评估（下载前先算）→ 下载 → 启动 → 验收
bash /root/vllm_deploy/check_env.sh
python3 /root/vllm_deploy/plan_deployment.py <模型名>
python3 /root/vllm_deploy/download_model.py <模型名>
cd /root/vllm_deploy && MODEL_PATH=/root/private_data/models/<模型名> \
  SERVED_NAME=<服务名> nohup bash start_template.sh > serve.log 2>&1 &
```
> 完整流程与验收命令集见 `skills/dcu-vllm-deploy/references/deploy_flow.md`。

---

## 上线工具三：dtk-ai-package-search（DCU AI 生态包检索）

### 工具作用
把光源（SourceFind）镜像站的海光 DCU AI 生态包做成**本地可离线检索的索引**，
输入包名直接拿到匹配当前 DTK / Python / torch 版本的 whl 直链与 `pip install` 命令。
核心解决三类痛点：

1. **官网只能一层层点，翻不动** —— 镜像站是 JS 驱动的文件服务，67 个包 × 多 DAS 目录，
   找一个包要点五六次还得手动「生成直链」。本工具把整棵树抓成 `packages.json`（**67 个包 /
   1268 个文件**，覆盖 DAS1.0~DAS1.8 及 `previous_release/` 历史版本），一条命令出结果。
2. **版本错配导致装完就崩** —— DCU 生态包必须同时对上 DTK（`dtk2604`）、Python（`cp310`）、
   torch（`torch271`）三个维度，装错的典型症状不是安装失败而是 `import` 报 `undefined symbol`
   或 `torch.cuda.is_available()` 返回 `False`。工具支持 `--from-env` 直接读节点上的
   `/opt/dtk/.info/version` 与 Python/torch 版本自动过滤，并在零结果时列出该包实际可用的组合，
   不让人瞎猜。
3. **DAS↔DTK 对应关系没有权威表** —— 从真实数据反推生成矩阵（`DAS1.8`↔`dtk2604`、
   `DAS1.7`↔`dtk25042`……），并标注了 **DAS1.4 不存在**、`DAS1.2` 内混有 `dtk24041` 文件
   这类容易踩的例外。

典型用例：`「DTK 26.04 + Python 3.10 要装 vllm，给我命令」` → 一条命令出可直接粘贴的
`pip install` 直链。

### 上线时间
- **2026-09-08**（由镜像站直链整理任务沉淀；索引与飞书文档
  <https://lhui08qsvi.feishu.cn/wiki/ApPYwC4VCieN70kGpr2cqkQCnOe> 同源）

### 复用方式
```bash
# 放入 skill 目录后即可让 Agent 调用；也可纯命令行使用：
cd skills/dtk-ai-package-search

python3 scripts/search.py --list-versions              # DAS ↔ DTK 对应关系
python3 scripts/search.py --info deepspeed             # 某包的完整版本矩阵
python3 scripts/search.py vllm --dtk 2604 --py 3.10 -f pip   # 出 pip 命令
python3 scripts/search.py deepspeed --from-env -f pip  # 在 DCU 节点上自动匹配本机环境
python3 scripts/search.py flash_attn --dtk 2604 -f wget      # 无网环境：先下载再拷贝

python3 scripts/refresh_index.py && python3 scripts/gen_matrix.py  # 刷新索引 + 同步矩阵文档
```
> 版本矩阵见 `references/version_matrix.md`，安装顺序与坑点手册见 `references/install_guide.md`。

> **逆向要点**（镜像站没有公开 API 文档）：目录列表接口是
> `GET /api-static/file/ListFile?CategoryID=4&Path=<路径>`，参数是**大写 P 的 `Path`** ——
> 写成小写 `path` 会被服务端静默忽略并永远返回根目录，极易误判成「接口不支持子目录」；
> 成功时 `code` 返回字符串 `"success"` 而非 `0`。

---

## 上线工具四：vllm-pooling-model-adapter（embedding 模型接入 vLLM 池化 runner）

### 工具作用
把任意 HuggingFace 的 **embedding / 向量检索 / 多模态检索**模型接进 vLLM 的 `pooling`
runner，跑成 OpenAI 兼容的 `/v1/embeddings` 服务。核心解决两类痛点：

1. **模型认不出来** —— HF 上大量 `xxxForEmbedding` 自定义类名不在 vLLM registry 里，
   `vllm serve` 直接报「Model architectures not supported」。但这些模型往往是
   「同家族生成模型 + 一个池化头」，权重完全同构。本工具给出**不改权重、不改结构**的
   适配法：子类化 + `is_pooling_model` 标记 + `DispatchPooler.for_embedding` + registry 注册，
   再用 `sitecustomize.py` 让 EngineCore 的 spawn 子进程也生效。
2. **向量算出来不对，但服务不报错** —— 池化位置、prompt 构造、归一化任何一处对不上，
   服务照常返回 200，精度悄悄掉。本工具给一套**四层数值对齐法**
   （模型&池化 → prompt 构造 → 池化位置 → 误差量级），每层把问题锁在一个环节，
   不用对着最终向量瞎猜。

典型用例：`「Trident-Qwen3VL-2B 用 vLLM 部署成 embedding 服务」` —— 适配模块 + 启动参数
+ 对拍脚本一条龙。

### 上线时间
- **2026-10-27**（由国芯国模黑客松 T02 · Trident-Qwen3VL-2B 在 BW1000 + vLLM 0.29 适配沉淀）

### 复用方式
```bash
# 0) 判型：能不能走这条路
python3 scripts/check_model_embeddable.py <模型目录>

# 1) 复制模板改三处（基类 / ARCH_NAME / 池化方式）
cp assets/adapter_template.py adapter/my_pooling_adapter.py
cp assets/sitecustomize.py   adapter/
export PYTHONPATH=/path/to/adapter:$PYTHONPATH

# 2) 起服务
vllm serve <MODEL> --runner pooling \
  --pooler-config '{"seq_pooling_type": "LAST"}' \
  --max-model-len 32768 --no-trust-remote-code

# 3) 四层对齐
python3 scripts/numeric_align.py --path <MODEL> --model <SERVED_NAME>
```

> **头号坑**：vLLM 的 embedding 请求 `add_generation_prompt` **默认 False**，
> 池化会落在用户轮结束符上。多数 embedding 模型要求 True。
> 实测同一 prompt：不开余弦 0.764，开了 **0.9999**。请求里必须显式带上。
>
> **次坑**：`/tokenize` 接口默认是 True，所以「tokenize 结果和参考一致」**不能**证明
> 真实推理时也一致——L2 和 L3 两层都要做。

---

## 上线工具五：dcu-vllm-backend-triage（DCU 上 vLLM attention 后端选型）

### 工具作用
诊断「DCU 上 vLLM 加载完权重、一跑推理就崩在 attention」这一类问题，一次定位到该用哪个
`--attention-backend`。DTK 版 vLLM 常常缺几个编译期扩展，导致默认选中的后端不可用：

| 现象 | 根因 |
| --- | --- |
| `AttributeError: '_OpNamespace' '_rocm_C' object has no attribute 'paged_attention'` | 缺 `vllm._rocm_C` → ROCM_ATTN 不可用 |
| `AssertionError: FlashAttention version not detected` | 缺 `vllm_flash_attn`（**不是**系统里的 `flash_attn`，两个包） |
| 两者都缺 | 用 `TRITON_ATTN`（纯 Triton，不依赖编译扩展） |

### 上线时间
- **2026-10-27**（BW1000 / DTK 26.04 / vLLM 0.29 实测：ROCM_ATTN ❌、FLASH_ATTN ❌、TRITON_ATTN ✅）

### 复用方式
```bash
python3 scripts/probe_attention_backends.py            # 体检 + 给建议
vllm serve <MODEL> ... --attention-backend TRITON_ATTN
```

> 注意与 `dcu-vllm-deploy` 里的 `dcu_cutlass_patch.py` 区分：那个是 **import 期**的
> `cutlass_*_supported()` 能力探测崩（量化路径），本工具是**推理期**的 attention 后端崩。
> 两者报错长得像（都是 `'_OpNamespace' '_C'`），但时机、算子、位置完全不同。

---

---

## 上线工具六：dcu-ms-swift-train-env（DCU 上的 ms-swift 训练环境重建）

### 工具作用
把 ms-swift 4.x 微调环境从 CUDA 栈整体重建为 DTK 栈。真正的难点不是「装哪个包」，而是
**torch / torchvision / triton / deepspeed / flash-attn 必须落在同一条 DTK 基线**——DTK 仓库里
`torch2120` 与 `torch2100` 两条线看起来都匹配，混用会装到一半无解。核心产物是一张包对齐表。

### 上线时间
- **2026-11-27**

### 复用方式
按 `SKILL.md` 的包对齐表逐条装，全部 `--no-deps`；装完跑冒烟基线判断环境是否真通。

### 关键坑
- **`--no-deps` 是铁律**：不加就会装上游 CUDA 版 torch，把 DAS 版顶掉。
- `No matching libraries found for flash_attn_2_cuda*.so`：海光 torch 的 SDPA flash 后端是运行时
  dlopen，缺包**不回退 math**，直接抛错；装 DTK 版 flash-attn。
- `Numpy is not available` = numpy 2.x 与 DTK torch ABI 不匹配，降到 1.26.4。
- ms-swift 4.6 把 `--train_type` 改名 `--tuner_type`，旧参数报 `remaining_argv`；
  `swift sft --help` 只打 6 行，查真参数用 `dataclasses.fields(SftArguments)`。
- 登录节点与计算节点镜像可能不同：同 env 在计算节点正常、登录节点报 `libmsgpackc.so.2` 缺失，
  从计算节点拷 `/usr/lib64/libmsgpackc.so.2*` 到 `$CONDA_PREFIX/lib/`（`pip install msgpack` 无用）。

---

## 上线工具七：dcu-bitsandbytes-build（源码编 HIP 后端）

### 工具作用
在 DCU / DTK 上从源码编出带 HIP 后端的 bitsandbytes，解决 QLoRA 训练报
`Configured ROCm binary not found at libbitsandbytes_rocmXX.so`。适用于源码树自带
`csrc/ops.hip` 的 ROCm 适配 fork；只有 `.cu` 的上游版本不适用。

### 上线时间
- **2026-09-07**

### 复用方式
按 `SKILL.md` 标准流程设 `ROCM_PATH` / `HCC_AMDGPU_TARGET` / `CMAKE_ARGS` 编译；
装完**必须 cd 出源码目录**再验证，否则 import 到的是源码树而不是安装副本。

### 关键坑
- 多 arch 不要一次全编（`kernels.hip` 12 万行），先编实际卡 `gcnArchName` 的第一段。
- 训练脚本里要再 export `ROCM_PATH=/opt/dtk` 和 `LD_LIBRARY_PATH=/opt/dtk/lib`，
  否则运行时 dlopen 找不到 `libamdhip64.so` / `libhipblaslt.so`。
- pip 端构建用 `CMAKE_ARGS` 比 `--config-settings` 稳（后端是 `scikit_build_core` 时尤其明显）。
- hipcc wrapper 只在 CMake < 3.29 且文件名不含 `hipcc` 时可能生效；3.29+ 一律用 clang++。

---

## 上线工具八：dcu-qwen3-omni-audio（让 Qwen3-Omni 真的出语音）

### 工具作用
Qwen3-Omni 的语音输出是 **thinker → talker → code2wav** 三段流水线，原生 vLLM 只实现 thinker
（日志 `Supported tasks: ['generate']`），必须走 vllm-omni 的 `--omni`。本 skill 给一张
「症状 → 根因 → 处理」判断链，避免把它误判成模型不支持。

### 上线时间
- **2026-10-23**

### 复用方式
按判断链顺序查：分支对齐 → `VLLM_USE_OPT_OP=0` → 显存预算 → stage 配置 → 清僵尸 → 验收。

### 关键坑
- vllm-omni 分支必须对齐 vLLM 小版本（0.15 → `dev_base_v0.15.0.rc1`），差一个大版本就
  `No module named 'vllm.inputs.engine'`。
- `lightop.op has no attribute 'rms_norm_opt'` → `VLLM_USE_OPT_OP=0`。
- 多引擎共卡时给 stage 显式 `kv_cache_memory_bytes`，跳过 profiling 竞态；
  code2wav 的 `max_num_batched_tokens` 要从 1e6 降下来（如 32768），否则吃约 25GB 激活显存。
- stage yaml 的 devices 在 `runtime.devices` 下，位置写错三 stage 起不来。
- 三 stage 都 ready 但端口不监听，多半是旧 APIServer 没死，先按第 5 步清僵尸。

---

## 上线工具九：dcu-vllm-bench-matrix（多并行方案 serving 压测）

### 工具作用
对同一个模型做「多并行方案 × 多并发」压测，产出服务可用性检查与吞吐 / TTFT / TPOT 数据。
核心产物是**按每卡吞吐归一化**的选型表，而不是绝对峰值——同一台 8 卡机，并行方案选错
吞吐能差 3 倍以上。

### 上线时间
- **2026-11-03**

### 复用方式
```bash
python3 scripts/bench_matrix.py --base-url http://127.0.0.1:8000 ...
python3 scripts/make_test_image.py     # 多模态模型压测用的固定图
```

### 关键坑
- **不要加 `--enforce-eager`**：关 CUDA Graph 损失约 4 倍吞吐（同 TP4 单请求 11.8 → 51 tok/s）。
- `--request-rate inf` + `--max-concurrency` 才是该并发峰值；默认泊松限速测的是另一回事。
- `--ignore-eos` 固定输出长度，否则不同方案因 EOS 位置不同不可比。
- **`--max-num-seqs` 必须 ≥ 最大压测并发**，否则是被服务端限流而非显存限制。
- 多实例要**并发压测再求和**，串行测会低估主机侧争用。
- **停服务用 `lsof` 别用 `ss`**：DCU 官方镜像常无 iproute2，`ss` 不存在，停止脚本会静默失效；
  也不要 `pkill -f "vllm serve"`，会误杀同机其它实例。
- 写进文档的命令必须原样跑一遍再交付（含 Windows 换行 `\r` 要清掉）。

---

## 上线工具十：dcu-vllm-decode-roofline（decode 归因与优化决策）

### 工具作用
小 batch decode 是**权重流式**问题：每步要把整个模型权重从 HBM 搬到片上。所以
「GEMM 占 profile 70%」几乎必然成立，但不等于 GEMM 低效。本 skill 用
「屋顶线 + 每步字节账本 + kernel 归因表」判断该改 kernel 还是该减字节。

### 上线时间
- **2026-10-25**

### 复用方式
量设备峰值带宽（5 分钟）→ 读 safetensors header 建每步字节账本（不加载权重）→
算效率（>75% 就换方向）→ 按 kernel 名+次数+时长归因 → 按收益排序选优化。

### 关键坑
- trace 里 `cpu_op` 是 aten 级（`aten::mm`），拿不到层名，归因只能靠 kernel 名。
- decode 窗口要自己切：以 prefill 特征 kernel 的最后出现位置为起点。
- 别用 `get_top_tokens` / local argmax 省 lm_head：只省 logits 搬运，权重流式一分不少。
- 压测必须固定 prepared cache、warmups=2、同 num_prompts，否则 0.5ms 的差就够误判。

---

## 上线工具十一：dcu-triton-pointer-triage（Triton 指针报错定性）

### 工具作用
排查 DCU 上 `Pointer argument (at N) cannot be accessed from Triton (cpu tensor?)`。
关键认知：该判定出自 `triton/backends/hcu/driver.py`，依据是
`hipPointerGetAttribute(..., DEVICE_POINTER=3, ptr)` 返回 `hipErrorInvalidValue`，
**不是** device.type 判断；`cpu tensor?` 只是兜底文案。厂商代码在该分支还有「不 return
就用未初始化 `dev_ptr`」的 UB，以及非 InvalidValue 错误码被吞的问题。

### 上线时间
- **2026-10-21**

### 复用方式
```bash
export RHOST=<ip> RUSER=root RPASS=<pwd>
python3 scripts/rsh.py 'docker ps'            # 跑命令
python3 scripts/probe_hip_ptr.py              # ctypes 复刻该检查（正常张量 rc=0 / CPU 张量 rc=1）
python3 scripts/put.py local remote           # 传文件
python3 scripts/get.py remote local           # 取文件
```
三步：先定性（ctypes 复刻基线）→ 核对版本漂移 → 再做复现矩阵。

### 关键坑
- **TP 对照常是假的**：同一模型不同 TP 会选不同专家投影实现（如 TP2 走 lightop marlin W16A16，
  TP4+ 才进 Triton fused_moe），横向对比无效；用 kernel 入口计数判别。
- 「复现不了」多数是版本漂移，先核对 DTK/vLLM/Triton 组合，别急着改代码。
- 提报厂商要问清四件事：修复 commit、driver.py 的 UB 是否修、不同 TP 实现是否文档化、
  旧栈镜像能否提供。

---

## 上线工具十二：dcu-rccl-test（容器内 RCCL 通信压测）

### 工具作用
在 DCU 集群（DTK + shca IB 网卡）容器内做 RCCL 性能测试，覆盖单机 8 卡与双机 16 卡
all_reduce、alltoall；含容器内机间免密（sshd 自定义端口 + mpirun 跨节点）。

### 上线时间
- **2026-11-27**

### 复用方式
前置检查（网络/IPC 必须 host 模式）→ 补依赖 → 配机间免密 → 跑测试 → 加调优参数。

### 关键坑
- 容器必须 `--network host` + `--ipc host`，否则跨机通信不通。
- 用 Python 生成 sshd 配置时，`printf '%%s\n'` 若未参与 `%` 格式化会落盘成非法 `%s` 行，
  sshd 报 `no argument after keyword` 起不来；写后必须 `tail` 校验。
- `LD_LIBRARY_PATH` 只加 `/workspace/topo_lib/lib`，不要加可能有断裂软链的 `/workspace`。
- bfloat16 与 alltoall 有必加参数；判读看 busbw 而不是绝对时延。
- 用户机器上「不删任何东西」是硬约束：配置只追加，日志只新增。

---

## 上线工具十三：wechat-miniprogram（微信小程序开发框架速查）

### 工具作用
WXML / WXSS / WXS、自定义组件、微信 API、云开发、生命周期与性能优化的速查手册。
属于「知识型 skill」，不产出固定交付物，用于写页面、查 API、判断能力边界。

### 上线时间
- **2026-09-01**

### 复用方式
直接问 Agent，或按需读 `references/`：`framework.md`（框架）、`components.md`（组件）、
`api.md`（接口）、`cloud.md`（云开发）、`getting_started.md`（起步）。

### 说明
内容以官方文档结构组织，示例覆盖常见页面模式；不含具体业务项目代码。

---

## 上线工具十四：interview-question-from-resume（简历出结构化面试题）

### 工具作用
读简历 PDF（可选附 JD），输出结构化面试题：主问题（引用简历原话作切口）+ 追问链
（角色时间线 / 技术深挖 / 结果验证）+ 考察点 + 加分信号 + 红旗信号，并按
「核验真实性 / 技术能力 / 行为性 / 情景性」配比。

### 上线时间
- **2026-10-08**

### 复用方式
提供简历文件并说明题量与侧重；可选给 JD，让部分题直接映射 JD 条款。

### 关键坑
- 整页直读会超上下文，按块切片读。
- 简历里的数字（QPS、提升倍数、团队规模）是主要「可攻击点」，每个都要有追问链。
- 红旗信号要写清「命中 N 条即存疑」，不要只列形容词。

---

## 上线工具十五：yanyu-exam-pipeline（言语理解试卷解析）

### 工具作用
用户发来整卷或错题，只处理**言语理解与表达**部分，逐题给答案 + 解析，按冻结版式
（`head.part.html`）组装成**单个 HTML** 直接交付；解题视角走随包附带的
`bundled/网友红领巾-perspective`。

### 上线时间
- **2026-09-19**

### 复用方式
整个目录（含 `bundled/`）复制到 `~/.workbuddy/skills/` 即可运行，无额外依赖。

### 关键坑
- 图片可能被模型能力限制拦截，优先要 PDF。
- 回忆版答案机构间有分歧，至少两个来源交叉验证，分歧处明示。
- PDF 提取常有重复语句/错别字/缺空格，按文意校正并标注。

---

## 上线工具十六：网友红领巾-perspective（复盘者视角）

### 工具作用
把一位公考复盘者的认知与表达方式整理成「心智模型 / 决策启发式 / 表达 DNA / 价值观层级」
四层结构，用于学习策略、备考决策、内容创作时借用其克制、高信息密度的复盘视角。

### 上线时间
- **2026-09-19**

### 复用方式
作为视角 skill 直接对话；也可被 `yanyu-exam-pipeline` 作为解题视角调用。

### 边界（重要）
- **不能**模仿口播（无字幕/转录，是本 skill 最大证据空白），不能预测具体反应，
  不代表其私下想法。
- 灵魂层分析基于公开素材推断，不是心理诊断；素材截止 2026-08-27。

---

## 上线工具十七：dcu-remote-ops（远程节点操作与镜像交付）

### 工具作用
把「在远程节点上干活」这件事标准化：探活 → 密码登录执行 → 传文件 → 容器内起服务 →
`docker commit` 固化补丁 → `save` 与 tar 校验 → 换机 load 验收。解决两个反复出现的灾难：

| 现象 | 根因 |
| --- | --- |
| 换机器后补丁「全没了」，镜像 tag 却一样 | `docker save` 只打包只读层，容器可写层的修改不在内 |
| 远端 `command not found` 但脚本继续跑，故障延后暴露 | 命令字符串里的反引号/`$`/`--long-flag` 被多层 shell 吃掉；bash 单条失败不中断 |

### 上线时间
- **2026-12-11**（整理自 2026-10 公安厅多模态三模型验证 + qwen-tts 换机迁移现场；
  `verify_tar.py` 已用 25GB / 45 层 commit 镜像与 34GB / 30 层原镜像实测，
  并用构造的假 `docker save` tar 跑过正负例：命中即 exit 0，未命中 exit 1）

### 复用方式
```bash
export RHOST=<INTERNAL_IP> RUSER=root RPASS='<password>'   # 凭据只走环境变量

python scripts/rsh.py "hostname; nproc; free -g | head -2"
bash scripts/probe_node.sh <container>          # 基线体检，[--] 项就是后续报错根因
python scripts/put.py ./patch.py /data/patch.py
python scripts/rsh.py "docker exec -d <c> bash /opt/fix/start.sh"

# 镜像交付
docker commit <c> <repo>:<tag>
docker save -o /data/<n>.tar <repo>:<tag>
python scripts/verify_tar.py /data/<n>.tar --grep "DCU PATCH" --grep "torchaudio"
```

### 关键坑
- **`docker save` 不含可写层**：先 `commit` 再 `save`，顺序反了就是「镜像在、补丁没了」。
- **commit 前清缓存**：`rm -rf /root/.cache/pip /tmp/torchinductor_root`，实测 1.11GB → 804MB。
- **验镜像必须挂 `/opt/hyhal`**，否则 `librocm_smi64.so.2: cannot open` 是假故障。
- **容器内 proxy 不 unset**，访问 `127.0.0.1` 会被代理拦成 503，看起来像服务挂了。
- **`pkill` 不释放显存**，只能 `docker restart`。
- **`/health` 200 ≠ 可服务**：多 stage 服务 stage 后起，必须再打真实请求。
- **别用 `du -sh` 比两机权重目录**，会把「完全相同」误判成「权重不同」，比对单个文件字节数。

---

## 目录结构（17 个 skill）

```
L4-workflow-ai/
├── README.md                        # 索引：分类表 + 快速开始 + 组合用法
├── tools-explain.md                 # 本文件：逐 skill 详细说明
└── skills/
    ├── dcu-remote-ops/              # SKILL.md + scripts/×5 + references/×2
    ├── dcu-vllm-deploy/             # SKILL.md + scripts/×6 + references/×3
    ├── dcu-vllm-backend-triage/     # SKILL.md + scripts/probe_attention_backends.py
    ├── vllm-pooling-model-adapter/  # SKILL.md + assets/×2 + scripts/×2
    ├── dcu-qwen3-omni-audio/        # SKILL.md（含三 stage 配置与验收脚本）
    ├── dcu-vllm-bench-matrix/       # SKILL.md + scripts/bench_matrix.py、make_test_image.py
    ├── dcu-vllm-decode-roofline/    # SKILL.md（屋顶线 + 字节账本 + 归因方法）
    ├── dcu-ms-swift-train-env/      # SKILL.md（包对齐表 + 冒烟基线）
    ├── dcu-bitsandbytes-build/      # SKILL.md（HIP 后端编译流程）
    ├── dcu-triton-pointer-triage/   # SKILL.md + scripts/rsh.py、get.py、put.py、probe_hip_ptr.py
    ├── dcu-rccl-test/               # SKILL.md（容器内单机/双机压测）
    ├── dtk-ai-package-search/       # SKILL.md + data/packages.json + scripts/×3 + references/×2
    ├── feishu-doc-write/            # SKILL.md + references/block_format.md + assets/template_append.xml
    ├── wechat-miniprogram/          # SKILL.md + references/×9 + _icon.svg
    ├── interview-question-from-resume/  # SKILL.md
    ├── yanyu-exam-pipeline/         # SKILL.md + head.part.html + bundled/网友红领巾-perspective/
    └── 网友红领巾-perspective/       # SKILL.md + references/research/×8
```

## 说明

- 前五个 skill（feishu-doc-write、dcu-vllm-deploy、dtk-ai-package-search、
  vllm-pooling-model-adapter、dcu-vllm-backend-triage）是 2026-09 至 10 月的首批沉淀；
  六到十七是 2026-09 至 12 月的第二批。
- `dtk-ai-package-search` 的 `data/packages.json` 是**快照而非实时数据**，头部 `generated_at`
  即时效；与官网对不上时先跑 `refresh_index.py`，再跑 `gen_matrix.py` 同步版本矩阵。
- 仓库内所有内网 IP、集群主机名、跳板机域名、代理凭据均已替换为
  `<INTERNAL_IP>` / `<NODE>` / `<ssh-host>` / `<user>:<pass>` 占位符；
  远程脚本一律从环境变量读 `RHOST` / `RUSER` / `RPASS`，不落盘。
- 核心链路：`dtk-ai-package-search` 决定**装什么版本** → `dcu-vllm-deploy` 决定**怎么跑起来**
  → `dcu-vllm-bench-matrix` / `decode-roofline` 决定**跑得多快** → `feishu-doc-write` 负责**归档**。
