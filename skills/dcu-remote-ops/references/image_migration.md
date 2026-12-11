# 镜像迁移：把「调好的容器」变成「换机器就能跑的 tar」

适用：在 A 机容器里改好了依赖/补丁，要让 B 机原样复现，而不是重走一遍踩坑。

## 前提认知

| 东西 | 进镜像？ | 说明 |
|---|---|---|
| 只读层（原镜像） | ✅ `docker save` 就这些 | 你下载的基础镜像 |
| 容器可写层（你的修改） | ❌ **save 不含** | pip 装的包、改过的 `.py`、手写 shim 全在这里 |
| 模型权重（bind mount） | ❌ | 单独拷 |
| 启动脚本 / 运行时参数 | ❌ | 单独给 |

结论：**先 `docker commit`，再 `docker save`**。顺序反了就是「镜像 tag 一样但补丁没了」。

## 步骤

### 1. 先证明补丁真的生效（在容器里，不是靠记忆）

```bash
docker exec <container> python3 -c "import sox, torchaudio; print('deps ok')"
docker exec <container> grep -c "DCU PATCH" /usr/local/lib/python3.*/dist-packages/transformers/modeling_rope_utils.py
```

检查点：每一项都能打印出预期结果。**任何一项靠「我记得装了」都不算**。

### 2. 清可写层垃圾

```bash
docker exec <container> bash -c "rm -rf /root/.cache/pip /tmp/torchinductor_root /tmp/shimtest"
```

检查点：`docker diff` 里不再有大量 cache 目录。

### 3. commit

```bash
docker commit <container> <repo>:<tag>
```

检查点：秒级返回；`docker images <repo>:<tag>` 的新镜像比原镜像大几百 MB（不是几 GB）。
若涨幅异常，回第 2 步。

### 4. 新镜像自检（不起服务，只验导入）

```bash
docker run --rm -v /opt/hyhal:/opt/hyhal:ro --entrypoint python3 <repo>:<tag> -c "
import sox, torchaudio
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
print('sox ok, torchaudio', torchaudio.__version__, 'rope keys', len(ROPE_INIT_FUNCTIONS))"
```

检查点：无 Traceback。漏挂 `/opt/hyhal` 会报 `librocm_smi64.so.2: cannot open shared object file`。

### 5. save + 校验

```bash
docker save -o /data/<name>.tar <repo>:<tag>
python scripts/verify_tar.py /data/<name>.tar --grep "DCU PATCH" --grep "torchaudio"
```

检查点：`verify_tar.py` 输出「全部通过」，且关键词命中文件在**最后一层**。
save 期间 CLI 长时间 0 写入属正常（见 pitfalls #16）。

### 6. 传到目标机

```bash
# 大文件：本地/中转机 tar 直传，别走 SFTP 递归
python scripts/put.py ./<name>.tar /data/<name>.tar
python scripts/rsh.py "stat -c %s /data/<name>.tar"
```

检查点：字节数与源侧一致（比对 `stat -c %s`，**不要用 `du -sh` 比目录**）。

### 7. 目标机 load + 起服务 + 真实请求

```bash
python scripts/rsh.py "docker load -i /data/<name>.tar && docker images | head"
python scripts/rsh.py "docker run -d --name <c> --network=host --ipc=host \
  --device=/dev/kfd --device=/dev/dri -v /opt/hyhal:/opt/hyhal:ro \
  -v /data/models:/models <repo>:<tag> sleep infinity"
python scripts/rsh.py "docker exec -d <c> bash /opt/fix/start_tts.sh"
```

检查点：`docker images` 的层数、大小与源侧一致；启动日志无 Traceback；`/health` 200 **且** 真实请求返回内容。

## 交付清单（缺一项就不可复现）

```
<name>.tar                    镜像本体（含补丁）
<weight_dir>/                 模型权重（字节数与源侧逐一比对）
start.sh                      启动脚本（参数化：模型路径、卡号、端口）
README / 启动说明             docker run 完整参数 + 冷启动耗时基线
verify 命令                   一条能让对方自证环境的命令
```

## 回滚

- 镜像没变：`docker rmi <repo>:<tag>` 后重新 load
- 容器起不来：`docker logs <c>` → 90% 是权重路径或 `/opt/hyhal` 没挂
- 显存被占：`docker restart <c>`（`pkill` 不释放）
