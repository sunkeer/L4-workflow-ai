# L4-workflow-ai

把 DCU 推理部署、训练环境搭建、算子排障、结果归档里**反复要做的动作**，沉淀成可复用的 WorkBuddy skill。

每个 skill 都是「一个目录 + 一份 `SKILL.md` + 可选脚本/参考资料」，可以直接复制到 `~/.workbuddy/skills/` 被 Agent 调用，也可以当纯命令行工具或排障手册单独使用。

> 单个 skill 的详细作用、上线时间、复用命令与坑点，见 [tools-explain.md](tools-explain.md)。

---

## 快速开始

### 方式一：全部装上

```bash
git clone https://github.com/sunkeer/L4-workflow-ai.git
cp -r L4-workflow-ai/skills/* ~/.workbuddy/skills/
```

### 方式二：只装一个

```bash
cp -r L4-workflow-ai/skills/dcu-vllm-deploy ~/.workbuddy/skills/
```

### 方式三：不装，直接看 / 直接跑

```bash
# 当手册看
less skills/dcu-vllm-deploy/SKILL.md

# 当 CLI 跑
python3 skills/dtk-ai-package-search/scripts/search.py --from-env pytorch
python3 skills/dcu-vllm-deploy/scripts/plan_deployment.py --model <模型目录>
```

> Windows 下把 `~/.workbuddy/skills` 换成 `C:\Users\<你>\.workbuddy\skills`。

---

## Skill 索引（17 个）

### 0. 远程运行与镜像交付

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [dcu-remote-ops](skills/dcu-remote-ops/SKILL.md) | 密码登录 SSH 远程干活：探活→执行→传文件→容器内起服务→commit 固化补丁→save 与 tar 校验→换机验收 | 「连不上这台机器」「远程跑个命令」「把改好的容器打成镜像」「换台机器复现不了」「tar 里到底有没有补丁」 | `SKILL.md` + `scripts/rsh.py`、`put.py`、`get.py`、`probe_node.sh`、`verify_tar.py` + 2 份 reference |

### A. DCU 推理服务

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [dcu-vllm-deploy](skills/dcu-vllm-deploy/SKILL.md) | 任意模型 → DCU 上的 OpenAI 兼容服务：先算显存再决定下不下载 | 「把这个模型部署到 DCU」「显存放不放得下」 | `SKILL.md` + `scripts/check_env.sh`、`plan_deployment.py`、`start_template.sh` |
| [dcu-vllm-backend-triage](skills/dcu-vllm-backend-triage/SKILL.md) | 权重加载成功、一跑推理就崩：一次定位该用哪个 `--attention-backend` | `_rocm_C` 缺 `paged_attention`、`FlashAttention version not detected` | `SKILL.md` + `scripts/probe_attention_backends.py` |
| [vllm-pooling-model-adapter](skills/vllm-pooling-model-adapter/SKILL.md) | HF embedding 模型接进 vLLM pooling runner，附四层数值对齐法 | `architectures ... not supported`、要做 `/v1/embeddings` 服务 | `SKILL.md` + `assets/adapter_template.py` + `scripts/numeric_align.py` |
| [dcu-qwen3-omni-audio](skills/dcu-qwen3-omni-audio/SKILL.md) | Qwen3-Omni 只出文本不出语音：thinker→talker→code2wav 三 stage 打通 | `--omni` 不识别、`vllm-omni` 导入失败、三 stage 起不来 | `SKILL.md` |
| [dcu-vllm-bench-matrix](skills/dcu-vllm-bench-matrix/SKILL.md) | 多并行方案 × 多并发压测，产出按**每卡吞吐**归一化的选型表 | 「TP2/TP4/TP8 哪个划算」「多实例并行吞吐」 | `SKILL.md` + `scripts/bench_matrix.py` |
| [dcu-vllm-decode-roofline](skills/dcu-vllm-decode-roofline/SKILL.md) | decode 屋顶线 + 每步字节账本 + kernel 归因，判断该改 kernel 还是减字节 | 「TPOT 降不下去」「Cmax 提不上去」「profile 出来了但不知道值不值得调」 | `SKILL.md` |

### B. DCU 训练环境

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [dcu-ms-swift-train-env](skills/dcu-ms-swift-train-env/SKILL.md) | ms-swift 4.x 从 CUDA 栈整体重建为 DTK 栈，核心是「同一条 torch 基线」包对齐表 | `Numpy is not available`、`libgalaxyhip.so 找不到`、`--train_type 不认识` | `SKILL.md` |
| [dcu-bitsandbytes-build](skills/dcu-bitsandbytes-build/SKILL.md) | 源码编出带 HIP 后端的 bitsandbytes，解决 `libbitsandbytes_rocmXX.so` 找不到 | DCU 上跑 QLoRA、bitsandbytes 报无 ROCm 后端 | `SKILL.md` |

### C. DCU 算子与通信

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [dcu-triton-pointer-triage](skills/dcu-triton-pointer-triage/SKILL.md) | 先证明 `Pointer argument ... (cpu tensor?)` 的真实语义（`hipPointerGetAttribute` 反查失败），再复现定性 | fused-MoE / Triton 算子在 TP/EP 下报指针错误 | `SKILL.md` + `scripts/rsh.py`、`get.py`、`put.py` |
| [dcu-rccl-test](skills/dcu-rccl-test/SKILL.md) | 容器内 RCCL 单机 8 卡 / 双机 16 卡 all_reduce、alltoall 压测标准流程 | 「跑一下 rccl-test」「机间通信压测」「容器内跨节点 mpirun」 | `SKILL.md` |

### D. 依赖与包管理

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [dtk-ai-package-search](skills/dtk-ai-package-search/SKILL.md) | 67 个包 / 1268 个文件的离线索引，对 DTK/Python/torch 出 whl 直链和 `pip install` | 「DTK 26.04 该装哪个版本」「某包有没有 DAS1.8 版本」 | `SKILL.md` + `scripts/search.py` + `data/packages.json` |

### E. 文档与前端

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [feishu-doc-write](skills/feishu-doc-write/SKILL.md) | 结构化内容可靠写进飞书：内容先落 `.xml` 再用 `@file` 传，绝不内联 | 「把这份复现步骤写到飞书」「往已有文档追加一章」 | `SKILL.md` + `assets/template_append.xml` |
| [wechat-miniprogram](skills/wechat-miniprogram/SKILL.md) | 微信小程序开发框架速查：WXML/WXSS/WXS、组件、API、云开发、生命周期 | 写小程序页面、调微信 API、云开发接入 | `SKILL.md` + `references/` |

### F. 个人效率

| Skill | 解决什么问题 | 触发场景 | 入口 |
|---|---|---|---|
| [interview-question-from-resume](skills/interview-question-from-resume/SKILL.md) | 简历 PDF（+JD）→ 结构化面试题：主问题 + 追问链 + 考察点 + 红旗信号 | 「按简历出 N 道题」「核验简历真假」「STAR 追问」 | `SKILL.md` |
| [yanyu-exam-pipeline](skills/yanyu-exam-pipeline/SKILL.md) | 整卷/错题 → 只做言语理解，按冻结版式出单个 HTML 解析页 | 「做一下这份卷子」「只做言语」「错题讲解」 | `SKILL.md` + `head.part.html` + `bundled/` |
| [网友红领巾-perspective](skills/网友红领巾-perspective/SKILL.md) | 公考复盘者的认知与表达操作系统，用于学习/备考/内容创作决策参考 | 需要克制、高信息密度的复盘视角 | `SKILL.md` + `references/` |

---

## 常用组合

**新模型上 DCU，从零到可交付**

```
dcu-remote-ops            连上机器 → probe_node.sh 体检 → 缺什么补什么
      ↓
dtk-ai-package-search     装对版本
      ↓
dcu-vllm-deploy           算显存 → 下载 → 起服务 → 验收
      ↓
dcu-vllm-backend-triage   起不来时定位 attention 后端
      ↓
dcu-vllm-bench-matrix     选并行方案（看每卡吞吐）
      ↓
dcu-vllm-decode-roofline  压 TPOT / 抬 Cmax
      ↓
feishu-doc-write          结论归档
```

**换机器复现调好的服务**：`dcu-remote-ops` 走完整条链 —— 容器里验证补丁生效 →
清理可写层 → `docker commit` → `docker save` → `verify_tar.py --grep` 证明补丁在最后一层 →
传 tar → `docker load` → 起服务 → 真实请求验收。**直接 `docker save` 会丢光容器里的修改。**

**训练栈重建**：`dcu-ms-swift-train-env` → `dcu-bitsandbytes-build`（QLoRA 需要时）

**算子/通信异常**：单卡算子报错走 `dcu-triton-pointer-triage`；多机不通走 `dcu-rccl-test`

**向量服务**：`vllm-pooling-model-adapter`（生成 runner 换成 pooling runner + 四层数值对齐）

---

## 目录结构

```
L4-workflow-ai/
├── README.md                  # 本文件：索引 + 快速开始 + 组合用法
├── tools-explain.md           # 每个 skill 的详细说明：作用 / 上线时间 / 复用 / 坑点
└── skills/
    ├── dcu-remote-ops/                # 远程执行 + 镜像交付：5 个脚本 + 2 份 reference
    ├── dcu-vllm-deploy/               # 部署主流程 + 6 个脚本 + 3 份 reference
    ├── dcu-vllm-backend-triage/       # attention 后端体检
    ├── vllm-pooling-model-adapter/    # pooling runner 适配模板
    ├── dcu-qwen3-omni-audio/          # Qwen3-Omni 三 stage
    ├── dcu-vllm-bench-matrix/         # 压测矩阵
    ├── dcu-vllm-decode-roofline/      # decode 归因
    ├── dcu-ms-swift-train-env/        # 训练环境重建
    ├── dcu-bitsandbytes-build/        # HIP 版 bitsandbytes
    ├── dcu-triton-pointer-triage/     # Triton 指针报错
    ├── dcu-rccl-test/                 # RCCL 通信压测
    ├── dtk-ai-package-search/         # 生态包离线索引（约 800KB 数据）
    ├── feishu-doc-write/              # 飞书文档写入
    ├── wechat-miniprogram/            # 小程序框架速查
    ├── interview-question-from-resume/# 简历出题
    ├── yanyu-exam-pipeline/           # 言语理解解析
    └── 网友红领巾-perspective/         # 复盘视角
```

---

## 约定

新增 skill 时请遵守：

1. **一个目录一个 skill**，必须含 `SKILL.md`，front matter 至少写 `name` + `description`（description 要包含触发词，Agent 靠它选技能）。
2. **凭据只走环境变量**，脚本里写 `os.environ.get("RPASS","")`，不落盘、不写默认值。
3. **不提交内网信息**：内网 IP、主机名、跳板机域名一律用 `<INTERNAL_IP>`、`<NODE>`、`<ssh-host>` 占位。
4. **数据快照要标时间**：索引类数据在头部记 `generated_at`，并说明刷新脚本。
5. **可验证优先**：能给检查点（期望输出、失败处理）就不要只写「执行命令」。

> 本仓库已按上述规则脱敏。部分 skill 的命令示例里保留了原始路径结构，落地时按自己环境替换。

---

## 说明

- 这些 skill 来自真实故障现场与真实交付，不是通用教程改写；命令、报错文本、阈值都对应具体版本。
- 版本相关结论有时效性（DTK 26.x / vLLM 0.15~0.29 / torch 2.11~2.12），跨大版本复用前先核对 `SKILL.md` 里的版本前提。
- 个人效率类 skill（面试出题、试卷解析、复盘视角）与硬件无关，可直接复用。
