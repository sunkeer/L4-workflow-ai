---
name: dcu-ms-swift-train-env
description: 在海光 DCU（DTK 26.04 / DAS1.8.5）上把 ms-swift 4.x 微调环境从 CUDA 栈整体重建为 DTK 栈，并跑通 SFT 冒烟。当用户说「ms-swift 在 DCU 上装不上」「torch 起来就 ImportError」「Numpy is not available」「libgalaxyhip.so 找不到」「No matching libraries found for flash_attn_2_cuda」「swift sft 报 --train_type 不认识」「要把 cuda 包换成 dtk 包」时使用。核心是一张「同一条 torch 基线」的包对齐表。
agent_created: true
---

# dcu-ms-swift-train-env —— DCU 上的 ms-swift 训练环境

## 为什么需要这套流程

DCU 上装训练栈的真实难点不是「装哪个包」，而是 **torch / torchvision / triton / deepspeed / flash-attn 必须落在同一条 DTK 基线**。DTK 仓库（download.sourcefind.cn:65024）里同时存在 `torch2120` 和 `torch2100` 两条线的构建，看起来都「匹配」，但混用的结果是一条断链：某个 ABI 版本号对上了，某个组件却没有对应构建，于是装到一半发现无解，只能整套回退。

实测结论：**DAS1.8.5 的 torch 2.10.0 是唯一自洽的组合**（torch + torchvision + triton + deepspeed + flash-attn 全有 torch2100 构建）。

## 包对齐表（已验证可用）

| 组件 | 版本 | DTK 目录 |
|---|---|---|
| torch | 2.10.0+das.opt1.dtk2604 | `pytorch/DAS1.8.5/` |
| torchvision | 0.25.0+das185.dtk2604.torch2100 | `vision/DAS1.8.5/` |
| triton | 3.6.0+das185.dtk2604.torch2100 | `triton/DAS1.8.5/` |
| deepspeed | 0.19.2+dtk2604.torch2100 | `deepspeed/DAS1.8.6/` |
| flash_attn | 2.8.3+das185.dtk2604.torch2100 | `flash_attn/DAS1.8.5/` |
| numpy | 1.26.4（PyPI/tuna） | — |

**没有 DTK 构建的**（不要浪费时间找）：`apex`（DAS1.8.5/1.8.6 都无 cp310）、`causal_conv1d`、`flash-linear-attention`。

## 步骤

先探 DTK 仓库真实文件名，别猜：

```bash
for v in DAS1.8.5 DAS1.8.6; do
  curl -sk "https://download.sourcefind.cn:65024/file/4/flash_attn/$v/" | grep -oE '[A-Za-z0-9_.+-]*cp310[^"]*\.whl'
done
```

重建环境（每步都要 `--no-deps`）：

```bash
module load compiler/dtk/26.04          # 关键，默认 25.04.4 会让 torch 报 libgalaxyhip.so.5
source <env>/bin/activate py3.10
B=https://download.sourcefind.cn:65024/file/4
PIP="pip install -q --no-deps --force-reinstall"

# 1 numpy 对齐 ABI
pip install -q "numpy==1.26.4" -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2 清 CUDA 包
pip uninstall -y -q cuda-toolkit cuda-bindings cuda-pathfinder
pip uninstall -y -q $(pip list | awk '/^nvidia-/{print $1}')

# 3 五件套
$PIP "$B/pytorch/DAS1.8.5/torch-2.10.0+das.opt1.dtk2604.2608131652.g28498c-cp310-cp310-manylinux_2_28_x86_64.whl"
$PIP "$B/vision/DAS1.8.5/torchvision-0.25.0+das185.dtk2604.torch2100.2608130858.gdcd044-cp310-...whl"
$PIP "$B/triton/DAS1.8.5/triton-3.6.0+das185.dtk2604.torch2100.2608131719.gb796b1-cp310-...whl"
$PIP "$B/deepspeed/DAS1.8.6/deepspeed-0.19.2+dtk2604.torch2100.2610101548.g11837a-cp310-...whl"
$PIP "$B/flash_attn/DAS1.8.5/flash_attn-2.8.3+das185.dtk2604.torch2100.2608132155.g9febea-cp310-...whl"

# 4 纯 python 依赖
pip install -q hjson py-cpuinfo ninja psutil packaging msgpack "qwen_vl_utils>=0.0.14"
```

验证：

```bash
python -c "import torch,torchvision,triton,numpy as np;print(torch.__version__,torch.version.hip,torch.cuda.device_count());print(torchvision.__version__,triton.__version__,np.__version__)"
python -c "import torchvision.ops;print('tv.ops OK')"
python -c "import torch;x=torch.randn(512,512,device='cuda');print(float((x@x).sum()))"
```

## 五个必踩的坑

1. **`--no-deps` 是铁律**。不加的话 pip 会去装上游 torch（CUDA 版），把 DAS 版顶掉，前面全白做。

2. **`No matching libraries found for flash_attn_2_cuda*.so`** —— 报在 `transformers/integrations/sdpa_attention.py`、栈底是 `torch.nn.functional.scaled_dot_product_attention`。海光 torch 的 **SDPA flash 后端是运行时 dlopen `flash_attn_2_cuda*.so`**，不像上游 PyTorch 编进 libtorch_cuda；**缺包时不回退 math 后端，直接抛错**。装 DTK 版 flash-attn 即解，装完提示变成 `sdpa adopt the new interface of flash-attn`。

3. **`Numpy is not available` / `from_numpy` 报错** = numpy 2.x 与 DTK torch ABI 不匹配，降到 1.26.4。

4. **ms-swift 4.6 把 `--train_type` 改名为 `--tuner_type`**，旧参数会报 `ValueError: remaining_argv`。另外 `swift sft --help` 只打 6 行（自定义解析器），要查真参数用：
   `dataclasses.fields(swift.arguments.SftArguments)`

5. **登录节点与计算节点镜像可能不同**：同一个 conda env 在计算节点 import 正常、在登录节点报 `libmsgpackc.so.2: cannot open shared object file`。从计算节点
   `cp -av /usr/lib64/libmsgpackc.so.2* $CONDA_PREFIX/lib/` 即可（home 共享）。注意 `pip install msgpack` 无用——那只是 Python 绑定，不含 C 库。

## 冒烟基线（用于判断环境是否真的通了）

Qwen3.5-2B / LoRA r=8 / 5 step / max_length 1024 / `--attn_impl sdpa`，单卡约 14 s：

```
step1 loss 2.375 -> step5 loss 0.799，token_acc 0.588 -> 0.938，memory 1.77 GiB
```

loss 不降或 token_acc 不动 → 不是环境问题了，去看数据/label。

## 混合架构模型的性能缺口

Qwen3.x 的 GDN（gated delta net）层在缺少内核时有两条 fallback（不报错，只是慢）：

- `causal_conv1d` 未装 → causal conv 走参考实现
- `flash-linear-attention` 未装 → `chunk_gated_delta_rule` 走参考实现

两者在 DTK 仓库都**没有构建**。`flash-linear-attention` 是纯 Python + Triton，值得直接 pip 试；`causal_conv1d` 要 hipify 编译，编不过就放弃（只影响速度）。做混合架构模型训练前必须先解决这两项，否则单步时间会差一个量级。

## 内网环境

无外网的集群通常把代理写在一个部署脚本里，先去找：

```bash
cat /public/ai_data/dl_model.sh | head -30      # 例：http://<user>:<pass>@<INTERNAL_IP>:3128
export https_proxy=...; export http_proxy=$https_proxy
```

export 后 pip / hf-mirror 才通。
