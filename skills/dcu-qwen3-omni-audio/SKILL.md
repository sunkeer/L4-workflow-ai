---
name: dcu-qwen3-omni-audio
description: 在海光 DCU（DTK 26.04 + vLLM 0.15.x das 版）上把 Qwen3-Omni 部署成「能出语音」的 OpenAI 兼容服务。当用户说 Qwen3-Omni 只有文本没有音频、vllm serve 不出语音、--omni 不识别、vllm-omni 导入报 ModuleNotFoundError / lightop has no attribute rms_norm_opt / 三 stage 起不来 / 显存 profiling 报错时使用。核心是五件事：vllm-omni 分支必须对齐 vLLM 小版本（0.15 → dev_base_v0.15.0.rc1）、VLLM_USE_OPT_OP=0、thinker 必须 TP2、stage yaml 的 devices 在 runtime.devices 下、显式 kv_cache_memory_bytes 跳 profiling 并把 code2wav 的 max_num_batched_tokens 从 1e6 降下来。
agent_created: true
---

# dcu-qwen3-omni-audio —— 让 Qwen3-Omni 在 DCU 上真的出语音

Qwen3-Omni 的语音输出是 **thinker → talker → code2wav** 三段流水线。
原生 vLLM 只实现 thinker（日志里 `Supported tasks: ['generate']`），所以**必须**走 vllm-omni 的 `--omni`。
这不是模型不支持，是启动命令问题 —— 先跟用户确认这一点，再动手。

## 判断链（照这个顺序查，别跳）

| 症状 | 根因 | 处理 |
|---|---|---|
| 日志 `Supported tasks: ['generate']`、全程无 talker/code2wav | 没走 omni pipeline | 加 `--omni` |
| `vllm serve --help` 里搜不到 omni | 该 omni 版本不接管 vllm CLI | 见「第 1 步」换分支 |
| `ModuleNotFoundError: No module named 'vllm.inputs.engine'` | omni 分支比 vLLM 新一个大版本 | 同上，换对齐分支 |
| `module 'lightop.op' has no attribute 'rms_norm_opt'` | lightop 版本没有该 kernel，而 DCU vllm 默认开 opt 算子 | `export VLLM_USE_OPT_OP=0` |
| `Error in memory profiling ... release GPU memory while profiling` | 多引擎共卡并发 profiling 竞态 | 给 stage 显式 `kv_cache_memory_bytes` |
| `Free memory on device cuda:0 (x/N) on startup is less than desired GPU memory utilization` | 别的引擎/僵尸进程占了显存 | 先清僵尸（见「第 5 步」），再核算预算 |
| 三 stage 都 ready 但 `8001` 不监听 / `address already in use` | 旧 APIServer 没死（清理脚本匹配失效） | 见「第 5 步」 |

## 第 1 步：分支必须对齐 vLLM 小版本

`pip list | grep vllm` 看到 `0.15.1+das.opt1.alpha.dtk2604`，就选 `dev_base_v0.15.0.rc1`；
0.21 的 `main` 快照配 0.15 一定炸。分支名规律：`dev_base_v<vllm小版本>.*`、`release/v<omni>...-vllm<ver>`。

```bash
cd /root/vllm-omni
git branch -a | grep -E "dev_base|release"        # 找对齐分支
git describe --tags 2>&1                            # 看现有 checkout 是哪个
git checkout -B dcu-v0.15 origin/dev_base_v0.15.0.rc1
pip install -e . --no-build-isolation --no-deps
```

**检查点**：装完 `pip list | grep vllm-omni` 应显示 `0.14.0`（别显示 `0.1.devNN`，那说明 checkout 不对）。
该分支会在 `[project.scripts]` 里把 `vllm` 也指到 `vllm_omni.entrypoints.cli.main:main`（正常现象），
`main.py` 里 `if "--omni" not in sys.argv` 时转发给真 vllm。装前先 `cp /usr/local/bin/vllm /root/vllm.real.bak`。

## 第 2 步：VLLM_USE_OPT_OP=0

DCU 版 vllm 的 `envs.py` 里这个变量 **lambda 默认 "True"**（dataclass 上写的 `= False` 不作数）：

```bash
grep -n "VLLM_USE_OPT_OP" -A 3 /usr/local/lib/python3.10/dist-packages/vllm/envs.py
python3 -c "import lightop.op as o; print([x for x in dir(o) if 'rms' in x.lower()])"
```

lightop 里没有 `rms_norm_opt` 就必须关：`export VLLM_USE_OPT_OP=0`（写进启动脚本）。

## 第 3 步：显存预算（64GiB 卡的关键约束）

- thinker bf16 每 rank 约 **29.78 GiB**（30B MoE），TP1 单卡 ≈ 59.6GiB → **64GiB 卡必 OOM**，必须 TP2。
- talker / code2wav 很小，但要和 thinker rank1 共卡。
- `gpu_memory_utilization` **只管 KV cache**，管不住激活显存。

## 第 4 步：stage 配置（字段位置最容易错）

`devices` 在 **`runtime.devices`** 下，不是顶层；支持 `"0,1"`（`stage_utils.py` 判逗号）。
用 Python 改 yaml 比手抄安全（字段名以本机 `vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml` 为准）：

```python
import yaml
cfg = yaml.safe_load(open('vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml'))
GiB = 1024**3
plan = {0: ('0,1', 2, 0.60, 8*GiB),   # thinker: TP2 摊两卡 + 8GiB KV
        1: ('1',   1, 0.20, 4*GiB),   # talker
        2: ('1',   1, 0.05, None)}    # code2wav
for st in cfg['stage_args']:
    d, tp, util, kv = plan[st['stage_id']]
    st['runtime']['devices'] = d
    ea = st['engine_args']
    ea['tensor_parallel_size'], ea['gpu_memory_utilization'] = tp, util
    if kv: ea['kv_cache_memory_bytes'] = kv        # 跳过 profiling 竞态
    if st['stage_id'] == 2:
        ea['max_num_batched_tokens'] = 32768       # 关键！原值 1000000 会吃 ~25GB 激活显存
yaml.safe_dump(cfg, open('/root/qwen3_omni_dcu_2card.yaml','w'), sort_keys=False, allow_unicode=True)
```

启动脚本 `/root/start_omni.sh`：

```bash
#!/usr/bin/env bash
set -e
source /opt/dtk-26.04/env.sh >/dev/null 2>&1
export VLLM_USE_OPT_OP=0
exec vllm serve /root/private_data/models/Qwen3-Omni-30B-A3B-Instruct \
  --omni --port 8001 --served-model-name qwen3-omni \
  --stage-configs-path /root/qwen3_omni_dcu_2card.yaml \
  --allowed-local-media-path /
```

`--tensor-parallel-size` / `--gpu-memory-utilization` / `--max-model-len` **不要在命令行给**，会和 stage 配置打架。
三 stage 串行加载，**启动约 5 分钟**，别用短 timeout 判死（超时 SIGTERM 会伪装成 `KeyboardInterrupt: terminated`）。

## 第 5 步：清理僵尸进程

1. **`pkill -f` 会杀掉自己**——这是唯一真坑。把 `pkill -f "vllm serve"` 贴进 `bash -c "..."`
   时，执行它的 shell 的 cmdline 里就含这串字，于是连自己一起被杀，表现为「命令无输出、exit -1」。
   放进脚本文件（`bash stop_omni.sh`）是安全的，或交互式写成 `[v]llm serve` / `PAT="vl""lm serve"`。
2. `pgrep -f`/`pkill -f` 本身**能**匹配带空格的 cmdline（内部把 NUL 换空格再比），`pgrep -af "vllm serve"` 正常。
   但**自己写 Python 读 `/proc/<pid>/cmdline` 拿到的是 NUL 分隔**，必须先 `replace(b"\x00", b" ")` 再匹配，
   否则永远不命中、旧 APIServer 一直霸着 8001，新进程报 `address already in use`。
3. pattern 以 `-` 开头要加 `--`：`pgrep -cf -- "-c from multiprocessing"`，否则被当成选项报错。

清理模式：`vllm serve`、`EngineCore`、`multiprocessing.spawn`、`omni_ar_worker`（后两个抓 stage worker）。
杀完用 `torch.cuda.mem_get_info(i)` 确认每张卡回到 ~63.7GiB 再启动；否则会报
`Free memory on device cuda:0 (x/64.0 GiB) on startup is less than desired GPU memory utilization`——
这个报错常被误读成配置问题，实际是上一轮没杀干净。

## 第 6 步：验收

```bash
curl -s http://127.0.0.1:8001/v1/models | head -c 200
# 默认（不传 modalities）→ 2 个 choice：文本 + 音频
curl -s -m 600 http://127.0.0.1:8001/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3-omni","messages":[{"role":"user","content":"你好"}]}' -o /root/r.json
python3 -c "
import json,base64;d=json.load(open('/root/r.json'))
print(len(d['choices']))
for i,c in enumerate(d['choices']):
    m=c['message']
    print(i, m.get('content'))
    if m.get('audio'): open(f'/root/a{i}.wav','wb').write(base64.b64decode(m['audio']['data']))"
file /root/a1.wav     # 期望 RIFF WAVE 16 bit mono 24000 Hz
```

用 `wave` + `audioop.rms` 判非静音（正常语音 peak≈1e4、rms≈1e3）。

### 从 Windows 本地经端口转发取 wav（0 字节排障）

服务在容器里、本地通过 `https://<ssh-host>:58043` 这类网关转发访问时，
**同样的 curl 管道在服务器上正常、本地却得到 0 字节 wav**，几乎都是本地 shell 的问题，不是服务/网关。
先确认网关没问题（外网 POST 应返回 200、约 140KB、`choices=2`、audio 2s 左右）。

三个已验证的 0 字节成因：

| 成因 | 现象 | 修法 |
|---|---|---|
| **单引号被当字面量**（cmd.exe / PowerShell 把 `'...'` 原样传出） | HTTP **400** `JSON decode error` | 用 `--data-binary @req.json`，或 PowerShell 原生发请求 |
| **Content-Type 丢失/被拆开** | HTTP **400** `Unsupported Media Type: Only 'application/json' is allowed` | 显式 `-ContentType 'application/json; charset=utf-8'` |
| **`grep` 不存在或 `\{200,\}` 不生效** | resp.json 正常（140KB+）但 wav 0 字节 | 改用 PowerShell 的 `ConvertFrom-Json`；或 `grep -oE '...{200,}'` |

诊断分水岭 —— **先落盘，别接管道**：

```bash
curl.exe -sS -m 600 -o resp.json -w "http=%{http_code} size=%{size_download}\n" \
  -H "Content-Type: application/json" --data-binary @req.json \
  https://<网关Host>/v1/chat/completions
```
`http=000` → 网络/转发问题；`4xx` → 引号或 Content-Type；`200` 但 wav 空 → grep/解码。

**PowerShell 实测可用（推荐 Windows 本地用这个）**：

```powershell
$ProgressPreference = 'SilentlyContinue'
$u = 'https://<网关Host>/v1/chat/completions'
$body = '{"model":"qwen3-omni","messages":[{"role":"user","content":"请一字不差地朗读：你好，请问有什么可以帮您？"}]}'
Invoke-WebRequest -Uri $u -Method Post -ContentType 'application/json; charset=utf-8' `
  -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile "$HOME\resp.json" -TimeoutSec 300
$j = Get-Content "$HOME\resp.json" -Raw | ConvertFrom-Json
[IO.File]::WriteAllBytes("$HOME\hello.wav",
  [Convert]::FromBase64String($j.choices[1].message.audio.data))
Get-Item "$HOME\hello.wav" | Select-Object Name, Length
```

注意 `[Text.Encoding]::UTF8.GetBytes(...)`：中文 body 必须显式转 UTF-8 字节，否则 PowerShell 默认编码会发乱码。

`modalities` 语义（0.14.0 实测，与上游 README 有出入，以实测为准）：

| 传参 | choices | 内容 |
|---|---|---|
| 不传 | 2 | text + audio（**推荐**） |
| `["text"]` | 1 | 纯文本（跳过 talker/code2wav，快） |
| `["audio"]` | 1 | 纯音频 |

**别用 `["audio"]` 做正式合成**：没有 thinker 文本兜底，talker 会一直往下生成，长度不可控。
实测同一句短话，音频时长在 **19.7s ~ 67.4s** 之间波动、延迟 38s ~ 122s；
默认方式稳定 13.9s 音频 / 25s 延迟且与回复文本一致。audio-only 只留给「验证 code2wav 有没有声音」。

## 已知次要噪音（无害）

`rope_scaling` 未识别键、`Please install lmslim`、`trust_remote_code is ignored`、
`pydub: Couldn't find ffmpeg`（只影响音频**输入**解码，输出 wav 不受影响）。

## 现成脚本（可直接复用，纯 curl 版）

`/root/omni_tts_test/` 下：`tts_test.sh`（单条：`-t` 文本 / `-m` modalities / `-a` 音频输入 / `-i` 图片输入）、
`run_tests.sh`（4 用例批跑）、`status_omni.sh`（端口+health+三阶段 ready+日志尾）、`stop_omni.sh`（清干净）。
机器上**没有 jq**，JSON 用 `grep -o` 抽：文本 `'"content":"[^"]*"' | head -1`，
音频 `'"data": *"[A-Za-z0-9+/=]\{200,\}"'`（音频 Base64 必然超长，用长度阈值区分内容字段）。
音频解码 `base64 -d` 直接落 `.wav`（自带 RIFF 头），时长 = 字节数 / 48000（24kHz×2B×mono）。

**音频输入实测可用且不需要 ffmpeg**：`sine_16k.wav` 用 `data:audio/wav;base64,...` 内联
→ 回答「这段音频里有一个持续的电子音。」+ 2.62s 语音，全程 6s。压缩格式（mp3/m4a）才可能需要 ffmpeg。

## 版本差异提醒

modelzoo 的 README 里那条 `vllm serve ... --tensor-parallel-size 2 ...` **不含 `--omni`**，
只覆盖「图/音/视频输入 → 文本输出」。别拿它当语音输出的依据。
