---
name: dcu-remote-ops
description: 用 SSH（paramiko 密码登录）远程操作 Linux/DCU 节点的标准步骤：连接与探活、传文件、容器内执行、docker commit 固化补丁、镜像 save 与 tar 校验、整机迁移验收。当用户说「连不上这台机器」「远程跑个命令」「把文件传到节点上」「把改好的容器打包成镜像」「换台机器复现这套服务」「镜像 tar 里到底有没有补丁」时使用。核心结论：docker save 不含容器可写层，必须先 commit；容器内 proxy 不 unset 会让 127.0.0.1 自测报 503。
---

# dcu-remote-ops —— 远程节点操作与镜像交付

远程干活最容易翻车的两类事：**命令在传的过程中被 sed/bash/引号吃掉**，以及**以为镜像带着自己的修改、其实没带**。本 skill 把这两类拆成可验证的步骤。

## 0. 前置与边界

| 项 | 要求 |
|---|---|
| 本地 | Python 3.8+ 且 `pip install paramiko` |
| 凭据 | 只走环境变量 `RHOST` / `RUSER` / `RPASS` / `RPORT`，**不写进脚本、不落盘、不进 git** |
| 权限 | 目标机需 root（或具备 docker 权限的用户）；容器操作用 `docker exec` |
| 适用 | 任何密码登录的 Linux 节点；DCU 相关坑见 §4、§5 |

```bash
export RHOST=<INTERNAL_IP> RUSER=root RPASS='<password>' RPORT=22
python scripts/rsh.py "hostname; nproc; free -g | head -2"
```

## 1. 先探活，别先猜凭据

```python
import socket
s = socket.socket(); s.settimeout(6)
s.connect(("10.x.x.x", 22))     # 连 22 端口，不要用 ping（内网常禁 ICMP）
```

| 现象 | 含义 | 处置 |
|---|---|---|
| `timed out` | 网络面不通：VPN 断、节点未开、安全组/防火墙 | 先确认能否从别的机器连；换跳板机；**不要反复重试密码** |
| `Connection refused` | 主机通但 sshd 没起 / 端口不对 | 换 `RPORT`，或让现场起 sshd |
| `Authentication failed` | 凭据错或只允许 key 登录 | 核对密码；改用 key |
| 连上但命令 `command not found` 且**不中断** | 命令被 shell 吃了（见 §3） | 改用「先落文件再执行」 |

## 2. 执行器：`scripts/rsh.py`

三个细节决定它能不能用在长任务上：

1. **分配 pty（220 列宽）** —— 否则 `docker exec -it`、`ss -lptn`、`journalctl` 这类依赖 TTY 的命令行为异常；
2. **stdout/stderr 交错实时输出** —— 服务启动日志能看到进度，而不是等进程退出；
3. **退出码透传 + 尾部 `[rsh] exit=N`** —— 远端失败不会被本地当成成功；超时统一返回 **124**（与 GNU `timeout` 一致）。

```bash
python scripts/rsh.py "docker ps --format '{{.Names}}'" 60
python scripts/rsh.py "cd /data && ./long_task.sh" 3600   # 长任务给足 timeout
```

> 长任务的正确姿势不是把 timeout 设成无限，而是**远端 `nohup ... &` 后台跑 + 本地轮询日志**（见 §4.2）。SSH 会话断了，远程任务不该跟着死。

## 3. 传文件：小文件走 SFTP，大文件走 tar

```bash
python scripts/put.py ./start.sh /data/qas/start.sh      # 单个小文件
python scripts/get.py /data/qas/serve.log ./serve.log    # 回取产物
```

**红线：不要把含反引号、`$`、引号、中文的正文塞进命令字符串。** 实测踩过：`--max-num-seqs`、`$port`、反引号包起来的命令在多层 shell 解析中被吃掉，而 bash 只报 `command not found`、**不会中断脚本**，错误会延后到几十分钟后才暴露。

正确做法固定三步：

```bash
# ① 本地写文件（Write 工具 / 编辑器，不要在命令行里 echo 正文）
# ② 传上去
python scripts/put.py ./patch_rope.py /data/qas/patch_rope.py
# ③ 远端按文件执行
python scripts/rsh.py "cd /data/qas && python3 patch_rope.py"
```

GB 级目录 / 模型 / 镜像：本地 `tar czf` → put → 远端 `tar xzf`，比 `sftp.put` 递归快且可断点重来。补丁目录打包时**别漏 `_soundfile*`、`trampoline` 这类下划线/隐藏目录**（`cp -r dir/*` 会漏，用 `cp -a dir/. dest/`）。

## 4. 容器内执行

### 4.1 起长任务

```bash
python scripts/rsh.py "docker exec -d <container> bash /opt/fix/start.sh"
python scripts/rsh.py "docker exec <container> tail -n 80 /data/serve.log"
```

- `-d` 让任务脱离 exec 会话，SSH 断开不杀进程；
- 需要显式给环境变量时 `docker exec -e KEY=VAL`，**注意容器创建时固化的变量会覆盖你的预期**（见 §4.3）；
- 启动脚本自己写日志到文件，不要依赖 `docker logs`（很多镜像的 stdout 被 entrypoint 接管）。

### 4.2 健康检查要轮询，不要单次判定

```bash
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:<PORT>/health)
  [ "$code" = "200" ] && break; sleep 5
done
```

`/health` 200 **不等于可服务**：多 stage 服务（vllm-omni / SGLang PD）是 API server 先起、推理 stage 后起，200 之后数秒内 `/v1/models` 仍可能 503。验收必须再打一次真实请求。

### 4.3 容器内自测：先 unset proxy

容器常内置 `http_proxy=http://<user>:<pass>@<proxy>:3128` 且**没有 `no_proxy`**，导致容器内访问 `127.0.0.1` 被代理拦成 **503**。任何容器内自测脚本开头：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
```

同理，`HIP_VISIBLE_DEVICES=0` 若在容器创建时被固化，容器内 `torch.cuda.device_count()` 恒为 1。换卡执行：

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1 <container> python3 -c "import torch;print(torch.cuda.device_count())"
```

## 5. 镜像交付：commit → 清理 → save → 校验

> **`docker save` 只打包只读层，不含容器可写层。** 你在容器里 `pip install`、`sed` 改过的 `.py`、手写的 shim，`save` 出来一个都不在——这是「换机器复现不了」的头号原因。

```bash
# ① commit（秒级，增量通常几百 MB）
docker commit <container> <repo>:<tag>

# ② 清可写层垃圾再 commit，体积能差 30%
docker exec <container> bash -c "rm -rf /root/.cache/pip /tmp/torchinductor_root /tmp/shimtest"

# ③ save（大镜像先静默打包，见下方坑）
docker save -o /data/<name>.tar <repo>:<tag>

# ④ 校验 tar 里到底有什么
python scripts/verify_tar.py /data/<name>.tar --grep "DCU PATCH" --grep "torchaudio"
```

| 坑 | 现象 | 处置 |
|---|---|---|
| commit 后才 save | 体积没涨但补丁没了 | 顺序不能反 |
| `docker save` 0 写入 | 卡在启动几分钟，`.docker_temp_*` 不出现 | daemon 内部打包中（约 90MB/s），看 `/proc/<dockerd-pid>/io` 的 `write_bytes` 增长 |
| 目标 tar 看不到 | `ls` 无文件 | save 先写临时名再 rename，属正常 |
| `docker run --rm` 验镜像报 `librocm_smi64.so.2` | 缺驱动挂载 | 必须 `-v /opt/hyhal:/opt/hyhal:ro` |
| `pkill` 后显存不释放 | 进程 defunct，卡仍占用 | `docker restart <container>`，kill 进程无效 |

镜像**带不走**的东西必须写进交付说明：模型权重（bind mount）、启动脚本、运行时参数（`--device=/dev/kfd`、`--ipc=host`、`-v /opt/hyhal`）。镜像 + 权重 + 启动命令三者齐了才算可复现。

详见 [references/image_migration.md](references/image_migration.md)；坑点全表见 [references/pitfalls.md](references/pitfalls.md)。

## 6. 换机器复现的验收清单

按顺序，每步都有硬检查点，任一步不过就停在原地，不要往下走：

| # | 步骤 | 检查点 |
|---|---|---|
| 1 | 探活 + 登录 | `[rsh] exit=0` |
| 2 | 基线体检 | `bash scripts/probe_node.sh` 输出卡数/DTK/容器/IB 齐全 |
| 3 | 传 tar + 权重 | 远端文件字节数与本地一致（用 `stat -c %s` 比，**别用 `du -sh` 比目录**） |
| 4 | `docker load` | `docker images` 里 tag、层数、大小与来源一致 |
| 5 | 起服务 | 日志无 Traceback；`/health` 200 |
| 6 | 真实请求 | 返回内容正确（不是 503、不是空） |
| 7 | 冷启动计时 | 记录「load → 可服务」耗时，下次现场对照 |

> 第 3 条是经验教训：用 `du -sh` 比目录总量会把「文件完全相同」误判成「权重不同」，因为目录总含日志/缓存。比单个文件的字节数才可靠。
