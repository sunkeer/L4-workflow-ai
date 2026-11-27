---
name: dcu-triton-pointer-triage
description: 排查海光 DCU 上 Triton/HIP 算子报 `Pointer argument (at N) cannot be accessed from Triton (cpu tensor?)` 这类「GPU 指针访问异常」的通用流程。当用户在 DCU 上遇到 fused-MoE / 各类 Triton 算子在多卡（TP/EP）下报指针错误、或要求复现并定性此类缺陷、或需要判断「升级 DTK/vLLM/Triton 后是否已修复」时使用。核心是先证明报错的真实语义（hipPointerGetAttribute 反查失败，而非 device.type 判断），再用 ctypes 直接复刻该检查做基线对照，最后才做复现矩阵。
agent_created: true
---

# dcu-triton-pointer-triage —— DCU Triton 指针报错定性流程

适用报错形态（措辞固定，出现在 `triton/backends/hcu/driver.py`）：

```
ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
→ RuntimeError: Worker failed with error '...'
```

## 第 0 步：先定性，别急着复现

`triton/backends/hcu/driver.py` 里的判定**不是** `arg.device.type != "cuda"`，而是向 HIP 运行时反查指针归属：

```c
uint64_t dev_ptr;
hipError_t status = hipSymbolTable.hipPointerGetAttribute(
    &dev_ptr, HIP_POINTER_ATTRIBUTE_DEVICE_POINTER, ptr_info.dev_ptr);
if (status == hipErrorInvalidValue) {
    PyErr_Format(PyExc_ValueError,
        "Pointer argument (at %d) cannot be accessed from Triton (cpu tensor?)", idx);
    ptr_info.valid = false;
}
ptr_info.dev_ptr = (hipDeviceptr_t)dev_ptr;      // ← 出错分支没 return，读未初始化 dev_ptr
```

行号随版本漂移（Triton 3.1.0 在 477，3.3.0 在 382），用 grep 定位：
`grep -rn "cannot be accessed from Triton" $(python -c "import triton,os;print(os.path.dirname(triton.__file__))")`

三条必须写进结论的推论：
1. 案发时 host 侧记录 `current_device == 张量所在 device`、`is_cuda == True` **与报错并不矛盾** —— 这类探针根本覆盖不到反查路径。别再用它「排除 CPU 张量」。
2. `cpu tensor?` 只是兜底文案。真实语义是「HIP 运行时无法把该地址认成设备内存」（跨进程、VMM 未登记、或参数表 ABI 错位）。
3. 厂商代码存在 UB + 错误码吞掉：非 `hipErrorInvalidValue` 的错误码被静默忽略后仍用未初始化指针启动 kernel。可作为缺陷点直接提报。

## 第 1 步：ctypes 复刻该检查，建立基线

跑 `scripts/probe_hip_ptr.py`。它不依赖模型，秒级出结果。预期（健康栈）：

| 对象 | attr=3 (DEVICE_POINTER) |
|---|---|
| 各卡上的设备张量 | `rc=0`，`out == ptr` |
| 跨卡张量（当前设备≠张量设备） | `rc=0`（HIP 统一虚拟地址，跨卡也能反查） |
| CPU 张量 | `rc=1` = `hipErrorInvalidValue` |

- 设备张量 `rc=0` → 检查本身没坏，若同报错出现，参数 N 就**真的是**驱动解析不了的指针。
- 设备张量也 `rc=1` → 问题在驱动/分配器层（VMM、expandable_segments、跨 fork），不是算子。
- 参考值：`HIP_POINTER_ATTRIBUTE_DEVICE_POINTER = 3`；attr=1(CONTEXT) 在 DTK26.04 返回 `801` 不支持；attr=2 返回 1=设备内存。

## 第 2 步：核对版本漂移（最常见的「复现不了」原因）

同一条报错可能在新栈上已经修掉。先把两边版本摆出来再下结论：

```python
import importlib.metadata as m
for p in ("torch","vllm","triton","amdsmi"): print(p, m.version(p))
```

已知案例（Qwen3-VL-30B-A3B fused-MoE，2026-10）：
- 报告栈 `torch 2.5.1 / vllm 0.11.0 / triton 3.1.0` → TP4 profile 崩
- 新栈 `torch 2.9.0 / vllm 0.15.1 / triton 3.3.0` → TP4、TP4+EP、TP8 全通过，MoE Triton kernel 进入 768/768/1536 次

**不要**声称「是某版本修好的」，除非拿到 commit；只能陈述「在 X 栈上未复现，在 Y 栈上曾复现」。

## 第 3 步：复现矩阵的陷阱 —— TP 对照可能是假的

同一个模型在不同 TP 下可能选**不同的专家投影实现**，横向对比无效。

判别方法：在 `dispatch_fused_moe_kernel` / `invoke_fused_moe_triton_kernel` 上挂只读 logger，
统计 kernel 入口次数；0 次就说明这个 TP 根本没走同一个 kernel。

实测（Qwen3-VL-30B-A3B）：
| TP | 入口次数 | 实际实现 |
|---|---|---|
| 2 | **0** | lightop marlin W16A16 汇编（`moe_w16a16_marlin_128x256x64_TN_BF16_{UP,DOWN}.co`）|
| 4 / 8 | 192/rank | `fused_moe.py` Triton kernel，加载 `E=128,N=<768/TP>,device_name=...json` |

**结论模板**：「TP2 通过 / TP4 失败」不得表述为「卡数增加导致失败」，两者比的是不同实现。

## 第 4 步：排除启动期阻断（到不了目标算子时）

DCU vLLM 分支上高频出现、与 TP 无关的阻断：

| 现象 | 根因 | 处理 |
|---|---|---|
| `from vllm import LLM` 抛 `The language_code module requires "pycountry"` | 镜像缺 `pycountry` | `pip install pycountry` |
| `fuse_rms_mrope_cuda(): incompatible function arguments` | `VLLM_USE_FUSED_RMS_ROPE` 声明默认 False 但 getter 硬编码 `"True"`，进 `lightop` 融合分支；`qwen3_moe.py` 调用点把 `epsilon` 传在 `q_residual/k_residual` 之前 | `export VLLM_USE_FUSED_RMS_ROPE=0`（同时提报缺陷）|
| 视觉 rotary Triton kernel 报同样的指针错 | 与 MoE 无关的独立缺陷 | 0.11 栈：patch `flash_attn.layers.rotary.apply_rotary_emb` + `MRotaryEmbedding.forward_hip`；0.15 栈：`ApplyRotaryEmb.forward_cuda = ApplyRotaryEmb.forward_native` |
| `invoke_fused_moe_kernel` 找不到 | 0.15 改名 | 改挂 `dispatch_fused_moe_kernel` / `invoke_fused_moe_triton_kernel` |

## 第 5 步：最小复现脚本要带的证据

厂商受理这类问题需要「证明不是网络/权重/显存问题」。脚本至少产出：

1. `result.json`：版本、模型 config sha256、判定状态、完整 traceback（**未被外层包一层的原始栈**）
2. `fused_moe_events.jsonl`：每个 rank 进入 kernel 前的 `rank / current_device / 张量 device / shape / dtype / stride / data_ptr`
3. 上述事件的 `hip_probe_A`：ctypes 直接调用 `hipPointerGetAttribute` 的原始 `rc`，证明「指针本身是好的」
4. 退出码区分「命中目标缺陷 / 停在无关 kernel / 环境错误」，便于回归

## 提报厂商的四问

1. 该缺陷对应修复是否已在新栈合入？commit 是哪个？
2. `driver.py` 指针校验的未初始化读取与错误码吞掉是否需要修？
3. 各 model 在不同 TP 下选用不同专家投影实现，是否应在文档中明示？（排障不可横向对比）
4. 旧栈环境已不可得时，能否提供对应版本的容器镜像以便复核？

## 远程复现的助手脚本

`scripts/rsh.py` / `put.py` / `get.py`：paramiko 密码登录，跑命令、传文件、取文件。
Windows 下没有 sshpass 时可直接用。用法：

```bash
export RHOST=<ip> RUSER=root RPASS=<pwd>
python rsh.py 'docker ps'            # 跑命令（带 pty，输出实时回传）
python put.py local.sh /remote/path  # 上传
python get.py /remote/result.json ./ # 下载
```

注意：远程命令里 **不要塞长 `sleep`**（会断连返回空）；后台任务用
`docker exec -d <ctr> bash -c '... > log 2>&1'` 拉起，再短轮询日志。
