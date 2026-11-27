---
name: dcu-bitsandbytes-build
description: 在海光 DCU / DTK 机器上从源码编译带 HIP(ROCm) 后端的 bitsandbytes，解决 "Configured ROCm binary not found at libbitsandbytes_rocmXX.so"、numpy ABI 警告、CMake hipcc wrapper 不支持等问题。当用户提到 DCU/DTK/hipcc/dcc 上装 bitsandbytes、QLoRA 量化训练缺 bitsandbytes CUDA/ROCm 后端时使用。
agent_created: true
---

# 在 DCU (DTK) 上编译 bitsandbytes 的 HIP 后端

适用于：源码树自带 `csrc/ops.hip` / `csrc/kernels.hip` 的 ROCm 适配 fork
（如 `bitsandbytes-rocm_enabled`）。若源码里只有 `.cu`，那是 NVIDIA 上游版本，
不要用本流程。

## 症状 → 原因速查

| 现象 | 原因 |
|---|---|
| `Configured ROCm binary not found at .../libbitsandbytes_rocm63.so` | 构建走的是默认 `cpu` 后端，只产出 `libbitsandbytes_cpu.so` |
| `import bitsandbytes` 不报错但功能不可用 | cextension 捕获异常后换成 mock lib，真正使用时才炸 |
| NumPy 1.x ABI 警告（torch import 时） | DTK 版 torch 用 numpy 1.x ABI 编的，环境却是 numpy 2.x |
| `CMAKE_HIP_COMPILER is set to the hipcc wrapper ... not supported` | CMake ≥3.29 禁止把名字含 "hipcc" 的东西当 HIP 编译器 |
| 改了源码/重新编译但 import 的仍是旧包 | 存在多份安装（源码 editable + site-packages），sys.path 命中错误那份 |

## 关键事实（已实测验证，j20r3n04, DTK 25.10, K500SM_AI）

- CMakeLists 第 35 行：`COMPUTE_BACKEND` **默认 `cpu`**，必须显式 `-DCOMPUTE_BACKEND=hip`。
- CMakeLists 275-279 行：ROCm 路径读的是 **`ENV{ROCM_PATH}`**，不是 `ROCM_HOME`；
  未定义时 fallback `/opt/rocm`（DTK 上是死路）。
- 产物名 = `_rocm` + `hipconfig --version` 解析的版本短号 → `hipconfig` 必须能在 PATH 找到，
  否则后缀缺数字，需软链改名。
- 第 334 行：`LIBRARY_OUTPUT_DIRECTORY = ${PROJECT_SOURCE_DIR}/bitsandbytes`，
  手动 cmake 编译时产物直接落进源码包目录。
- `hipcc --version` 在 DTK 上只输出 `dcc version:`，**没有** `HIP version:` 行，
  CMake 无法判定编译器版本 → 不要用 hipcc，直接用 `clang++`。

## 标准流程

```bash
# 0) 环境探测
python3 -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, p.gcnArchName)"
which hipconfig && hipconfig --version          # 决定 .so 后缀，如 6.3.26113 → rocm63
ls /opt/dtk/lib/cmake/ | grep -iE "hipblas|hiprand|hipsparse"   # hipblaslt 缺失会在 configure 阶段报错
python3 -c "import numpy; print(numpy.__version__)"             # 必须是 1.x

# 1) 环境（ROCM_PATH 是 CMake 唯一认的变量）
export ROCM_PATH=/opt/dtk
export ROCM_HOME=/opt/dtk
export PATH=/opt/dtk/bin:/opt/dtk/llvm/bin:$PATH
export LD_LIBRARY_PATH=/opt/dtk/lib:$LD_LIBRARY_PATH
export CMAKE_PREFIX_PATH=/opt/dtk
pip3 install "numpy==1.26.4"        # DTK torch 是 numpy 1.x ABI，必须降

# 2) 清理
cd ~/bitsandbytes-rocm_enabled
rm -rf build _skbuild dist *.egg-info

# 3) 配置 + 编译（clang++ 方案，绕过 CMake 对 hipcc wrapper 的禁用）
ARCH=$(python3 -c "import torch;print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])")
cmake -B build -S . \
  -DCOMPUTE_BACKEND=hip \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk \
  -DCMAKE_PREFIX_PATH=/opt/dtk \
  -DBNB_ROCM_ARCH="$ARCH" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) 2>&1 | tail -40
```

configure 成功标志：

```
Configuring bitsandbytes (Backend: hip)
The HIP compiler identification is Clang 17.0.0   (DTK 25.10)
HIP Compiler: /opt/dtk/llvm/bin/clang++
HIP Targets: gfx928
hipblas VERSION: 2.3.0 / hiprand VERSION: 2.11.0 / hipsparse VERSION: 3.1.2
```

产物：`bitsandbytes/libbitsandbytes_rocm63.so`（约 1.3 MB；cpu 版只有 32 KB，可用大小快速判断）。

## 安装与使用

源码树若是 editable install，直接在源码目录外 import 可能仍命中 site-packages 里的旧 CPU-only 包。
两种处置：

```bash
# 快：把新 .so 拷进实际生效的那份
SP=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
cp bitsandbytes/libbitsandbytes_rocm63.so $SP/bitsandbytes/

# 干净：卸载重来（注意要 uninstall 到没有残留为止）
pip3 uninstall -y bitsandbytes
cd ~/bitsandbytes-rocm_enabled
CMAKE_ARGS="-DCOMPUTE_BACKEND=hip -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
 -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk -DCMAKE_PREFIX_PATH=/opt/dtk -DBNB_ROCM_ARCH=$ARCH" \
pip3 install . -v
```

## 验证（务必 cd 出源码目录）

```bash
cd /tmp && python3 -c "
import torch, bitsandbytes as bnb
print(bnb.__version__, bnb.__file__)
print(bnb.cextension.lib)                       # 不能是 ErrorHandlerMockBNBNativeLibrary
import bitsandbytes.functional as F
x = torch.randn(128, 256, device='cuda', dtype=torch.float16)
q, s = F.quantize_blockwise(x)
print('quant ok', q.shape, s.shape)
"
```

## 坑点清单

- 多个 arch 不要一次全编（`kernels.hip` 12 万行，每 arch 几分钟），先编实际卡的
  `gcnArchName` 第一段（如 `gfx928:sramecc+:xnack-` → `gfx928`）。
- 训练作业脚本里必须再 export `ROCM_PATH=/opt/dtk` 与 `LD_LIBRARY_PATH=/opt/dtk/lib`，
  否则运行时 dlopen 找不到 `libamdhip64.so` / `libhipblaslt.so`。
- 需要 pip 端构建时，`CMAKE_ARGS` 环境变量比 `--config-settings` 更稳（后端是
  `scikit_build_core.setuptools.build_meta` 时尤其如此）。
- hipcc wrapper（`--version` 时 echo "HIP version: x.y.z"）只在 CMake <3.29 且文件名
  不含 "hipcc" 时才可能生效；CMake 3.29+ 一律请用 clang++。
