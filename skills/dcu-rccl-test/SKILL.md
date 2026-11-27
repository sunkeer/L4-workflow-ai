---
name: dcu-rccl-test
description: 在海光 DCU 集群（DTK + shca IB 网卡，BW/K100 系列）上做容器内 RCCL 通信性能测试（rccl-test）的标准流程，覆盖单机 8 卡与双机/多机 16 卡 all_reduce、alltoall。当用户要求在 DCU 节点上跑 rccl-test / RCCL 带宽测试 / 机间通信压测，或需要配置容器内机间 SSH 免密（sshd 自定义端口 + mpirun 跨节点拉起）时使用。已用 <NODE> + <NODE> 双机 16 卡 BW 节点（4×400Gb/s shca）实测验证：all_reduce float busbw ≈124 GB/s @4G。
---

# dcu-rccl-test —— DCU 容器内 RCCL 性能测试

## 前置检查（先摸清环境，别照抄命令）

| 检查项 | 命令（宿主机 → 容器） | 期望 |
|---|---|---|
| 容器网络/IPC 模式 | `docker inspect <c> --format "{{.HostConfig.NetworkMode}} {{.HostConfig.IpcMode}}"` | host / host（否则跨机通信不通） |
| DCU 卡数 | `docker exec <c> rocm-smi --showproductname` | 每节点 8 张 |
| IB 网卡与速率 | `docker exec <c> ibv_devices` + `ibstat shca_0` | shca_0~3，Rate 400，State Active |
| 工具链 | `ls /opt/dtk* /opt/mpi/bin/mpirun /opt/hyhal/lib` | DTK、OpenMPI、hyhal 齐备 |
| rccl-test 是否已编译 | `ls /workspace/rccl-test-250609/build/` | 有 all_reduce_perf 等二进制 |
| topo 插件 | `find / -name librccl-net-shca.so*` 与 `*topo*.xml` | /workspace/topo_lib/lib 有软链 + xml |

**网卡名必须现场确认**（`ip -o -4 addr`），文档示例里的 eth0 / eno2 不能照抄；MPI 控制面与 `NCCL_SOCKET_IFNAME` 都用承载节点 IP 的那张卡。

## 步骤 1：准备依赖（缺什么补什么，不重复做）

```bash
cd /workspace && tar -xzf topo_lib.tar.gz     # 只有缺 /workspace/topo_lib 时才做
cd topo_lib/lib
ln -sf librccl-net-shca.so.0.0.0 librccl-net-shca.so
ln -sf librccl-net-shca.so.0.0.0 librccl-net-shca.so.0
```

rccl-test 编译（仅源码存在但未编译时）：
```bash
cd rccl-test-250609 && make MPI=1 MPI_HOME=/opt/mpi HIP_HOME=/opt/dtk RCCL_HOME=/opt/dtk
```

## 步骤 2：机间免密（两节点容器内都要做）

用 paramiko/免密 SSH 从本地驱动，避免交互式输入密码。

1. `/etc/ssh/sshd_config` 追加 `PermitRootLogin yes`
2. `/etc/ssh/ssh_config` 追加（**不做这一步 mpirun 会卡在 host key 校验**）：
   ```
   Host *
       StrictHostKeyChecking no
       UserKnownHostsFile /dev/null
   ```
3. `ssh-keygen -t rsa -N "" -f /root/.ssh/id_rsa`，互换 pub 追加进对方 `authorized_keys`
4. `mkdir -p /run/sshd && /usr/sbin/sshd -p 4567`（端口自选，容器 host 网络会占用宿主机该端口）
5. 容器内 `/etc/hosts` 追加主机名，**mpirun -H 只能写 hosts 里定义的名字，不能写 IP**：
   ```
   <INTERNAL_IP>    dcu-01
   <INTERNAL_IP>    dcu-02
   ```
6. 验证：`ssh -p 4567 -o BatchMode=yes root@dcu-02 hostname`

## 步骤 3：跑测试

统一脚本（存成 `/workspace/run_rccl.sh`，`./run_rccl.sh <np> <hosts> <bin> <args...>`）：

```bash
cd /workspace/rccl-test-250609
export ROCM_PATH=/opt/dtk
export LD_LIBRARY_PATH=/opt/hyhal/lib:/workspace/topo_lib/lib:$LD_LIBRARY_PATH
mpirun --allow-run-as-root --prefix /opt/mpi \
  --mca btl_tcp_if_include eth0 \
  --mca plm_rsh_agent "ssh -p 4567" \
  -x NCCL_SOCKET_IFNAME=eth0 \
  -x HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -x HSA_FORCE_FINE_GRAIN_PCIE=1 \
  -x NCCL_PXN_DISABLE=0 \
  -x NCCL_NET_PLUGIN=shca \
  -x NCCL_TOPO_FILE=/workspace/topo_lib/built-in-508-topo-input-tj-default.xml \
  -x ROCM_PATH -x LD_LIBRARY_PATH \
  -x NCCL_NET_GDR_LEVEL=PHB -x NCCL_NET_GDR_READ=1 \
  -np "$1" -H "$2" "${@:3}"
```

- 双机 16 卡：`./run_rccl.sh 16 dcu-01:8,dcu-02:8 ./build/all_reduce_perf -b 128 -e 4G -f 2 -g 1 -d float`
- 单机 8 卡基线：`./run_rccl.sh 8 dcu-01:8 ./build/all_reduce_perf ...`
- 建议矩阵：float / half / bfloat16 各一次；另跑 alltoall_perf 看跨机全交换
- 输出有大量 `Launch params ... larger than launch bounds` 噪音，`grep -v launch_bounds` 过滤
- 单节点先跑 `-e 256M` 冒烟，再跑完整 4G；16 卡 10 个用例约 3 分钟

## 步骤 4：调优参数（bfloat16 和 alltoall 必加）

```
-x NCCL_SIMPLE_CHANNELS=20 \
-x RCCL_P2P_XHCL_CHANNEL_NUM=16 \
-x RCCL_COLL_XHCL_CHANNEL_NUM=16 \
-x RCCL_PXN_GPU_BALANCE=1 \
-x RCCL_NET_PLANE=shca_0,shca_3|shca_1,shca_2
```

实测（BW 节点，4×400Gb/s，@4G busbw）：float 123.94→124.01（已饱和，几乎无变化）；
bfloat16 102.92→116.42（+13%）；alltoall 8.43→11.54（+37%）。

## 结果判读基准

- 取 **busbw**（GB/s），out-of-place 列；只看 ≥256M 的大包区间，小包是延迟主导不看带宽
- 4×400Gb/s = 200 GB/s 单向线速；all_reduce busbw ≈124 GB/s（约 62% 线速）属正常
- **双机 16 卡不应低于单机 8 卡**：BW 节点实测单机 120.5、双机 123.9 GB/s。若双机明显更低，
  优先查 IB 网卡 State 是否 Active、NCCL_NET_PLUGIN 是否生效、topo 文件路径是否正确
- alltoall 跨机天然远低于 all_reduce（实测 8~11 GB/s），不是故障
- 结尾 `Out of bounds values : 0 OK` 才算结果校验通过

## 坑

- 用 python 生成 shell 命令时，`printf '%%s\n'` 若该字符串**没有**参与 `%` 格式化，
  `%%s` 会原样落盘成非法配置行 `%s`，导致 sshd 报 `no argument after keyword` 起不来。
  写配置后必须 `tail` 校验，发现错误行就地 sed 修正（只改自己写入的行）。
- 不要往 `LD_LIBRARY_PATH` 里加 `/workspace` 这种可能有断裂软链的目录，只加 `/workspace/topo_lib/lib`。
- 用户机器上「不要删除任何东西」是硬约束：配置一律追加，日志与脚本只新增；
  需要清理时先列出并征得同意。
