#!/usr/bin/env bash
# DCU 节点基线体检（宿主机侧）。只读，不改环境。
# 用法：bash probe_node.sh [container_name]
# 输出每一项都带 [OK]/[--] 标记，缺哪项先补哪项，别急着起服务。
set -u

CONTAINER="${1:-}"
ok()   { echo "[OK] $*"; }
miss() { echo "[--] $*"; }

echo "==== 1. 主机 ===="
echo "hostname : $(hostname 2>/dev/null || echo '?')"
echo "kernel   : $(uname -r)"
echo "os       : $( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || echo '?')"
echo "cpu      : $(nproc) 核"
free -g | awk 'NR<=2'
echo "disk(/data): $(df -h /data 2>/dev/null | tail -1 | awk '{print $2" total, "$4" avail"}')"

echo "==== 2. DCU 卡 ===="
if command -v hy-smi >/dev/null 2>&1; then
  hy-smi -L 2>/dev/null | head -10 || miss "hy-smi 执行失败"
elif command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showproductname 2>/dev/null | grep -iE "card|series" | head -10
else
  miss "宿主机无 hy-smi/rocm-smi（通常代表没装驱动或工具在容器内）"
fi
[ -e /dev/kfd ] && ok "/dev/kfd 存在" || miss "/dev/kfd 不存在（驱动未加载）"
[ -d /opt/hyhal ] && ok "/opt/hyhal 存在（容器必须挂载此项）" || miss "/opt/hyhal 缺失"

echo "==== 3. 工具链 ===="
for d in /opt/dtk* ; do [ -d "$d" ] && echo "dtk dir  : $d"; done
HIPCC="$(ls -d /opt/dtk*/bin/hipcc 2>/dev/null | head -1)"
if [ -n "$HIPCC" ]; then echo "hipcc    : $("$HIPCC" --version 2>/dev/null | head -2 | tr '\n' ' ')"; else miss "未找到 hipcc"; fi

echo "==== 4. Docker ===="
if command -v docker >/dev/null 2>&1; then
  ok "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null)"
  echo "-- 运行中容器 --"
  docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}' 2>/dev/null | head -15
else
  miss "宿主机无 docker"
fi

echo "==== 5. 高速互联 ===="
if [ -d /sys/class/infiniband ]; then
  for dev in /sys/class/infiniband/*; do
    n=$(basename "$dev")
    rate=$(cat "$dev/ports/1/rate" 2>/dev/null)
    state=$(cat "$dev/ports/1/state" 2>/dev/null)
    echo "ib       : $n  $rate  $state"
  done
else
  miss "无 /sys/class/infiniband（多机 TP/EP / PD 分离会不通）"
fi

echo "==== 6. 容器内（可选） ===="
if [ -n "$CONTAINER" ]; then
  docker exec "$CONTAINER" bash -lc '
    echo "python   : $(python3 -V 2>&1)"
    python3 - <<PY 2>/dev/null || echo "[--] 容器内 torch 不可用"
import torch, sys
print("torch    :", torch.__version__)
print("devices  :", torch.cuda.device_count())
try:
    free, total = torch.cuda.mem_get_info(0)
    print("gpu0 mem :", round(total/2**30), "GiB total,", round(free/2**30), "GiB free")
except Exception as e:
    print("gpu0 mem : n/a", e)
PY
  ' 2>/dev/null || miss "容器 $CONTAINER 不存在或无 docker exec 权限"
fi

echo "==== 完成：任何 [--] 都别放过，是后续 90% 报错的根因 ===="
