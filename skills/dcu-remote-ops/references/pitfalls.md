# 远程操作坑点全表

每条都标注了**怎么发现的**，而不是只给结论——判断「这次是不是同一个坑」靠的是现象。

## A. 命令传输类

| # | 现象 | 根因 | 处置 |
|---|---|---|---|
| 1 | 远端报 `command not found`，但**脚本继续往下跑**，故障延后几十分钟才暴露 | 命令字符串里的反引号、`$var`、`--max-num-seqs` 被多层 shell 解析吃掉；bash 对单条命令失败不中断 | 正文一律「本地写文件 → put → 远端按文件执行」，不要 `python -c "..."` 塞长正文 |
| 2 | `python -c` 里的 f-string / 引号嵌套怎么调都不对 | 命令经过了 本地 shell → ssh → 远端 bash 三层引号 | 同上，改用 `.py` 文件 |
| 3 | 长任务在 SSH 断开后消失 | 前台进程随会话 SIGHUP | 远端 `docker exec -d` 或 `nohup ... &`，日志落文件，本地轮询 |

## B. 容器环境类

| # | 现象 | 根因 | 处置 |
|---|---|---|---|
| 4 | 容器内自测访问 `127.0.0.1` 返回 **503**，宿主机同一请求正常 | 容器内置 `http_proxy` 且无 `no_proxy`，本机流量被代理拦 | 自测脚本开头 `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy` |
| 5 | 容器内 `torch.cuda.device_count()` 恒为 1，明明有 8 卡 | 容器创建时固化 `HIP_VISIBLE_DEVICES=0` | `docker exec -e HIP_VISIBLE_DEVICES=0,1 ...`；注意 `HIP_VISIBLE_DEVICES_IDX` 是另一个变量，别动 |
| 6 | `pkill` 掉服务后显存不回收（进程变 defunct，卡仍占几十 G） | 进程未正常退出，驱动侧资源未释放 | `docker restart <container>`；kill 进程无效 |
| 7 | 容器内 `pip install` 慢到不可用 | 代理链路 + 公网绕行 | 从**已装好的相邻容器** `tar czf` 打包依赖拷过去；比现场装快一个数量级 |
| 8 | `pip install <pkg>` 后整个环境坏掉（transformers 被顶到大版本） | 依赖传递升级 | 装框架插件用 `--no-deps`，缺的依赖单独补；先 `pip show <pkg>` 记基线版本 |
| 9 | `--restart=always` 的服务挂了不重启 | 容器主进程是 `sleep infinity`，永不退出 → restart 策略永不触发 | 用外部 watchdog 循环（`docker inspect` 判状态 + `docker restart`），不要指望 docker 的 restart 策略 |

## C. 服务验收类

| # | 现象 | 根因 | 处置 |
|---|---|---|---|
| 10 | `/health` 返回 200，但请求 503 | 多 stage 架构：API server 先起、推理 stage 后起 | 200 之后再打真实请求，轮询 `/v1/models` 直到可用 |
| 11 | 压测把服务打挂，之后全 `EngineDeadError` | 请求进行中强杀客户端，engine core 崩溃 | 压测客户端必须等响应或超时优雅退出；挂了只能重启服务 |
| 12 | 冷启动被判超时失败 | 大模型冷启动可达数分钟（权重加载 + 图捕获） | 验收脚本内置等待（≥240s 轮询），不要 30s 判死 |
| 13 | 服务起来了但模型名不认 | 未设 `--served-model-name`，`model` 字段是完整路径 | 请求里用绝对路径，或启动时显式指定 |

## D. 镜像交付类

| # | 现象 | 根因 | 处置 |
|---|---|---|---|
| 14 | 换机器后「补丁全没了」，但镜像 tag 一样 | `docker save` 只含只读层，容器可写层的修改不在内 | `docker commit` 后再 save；用 `verify_tar.py --grep` 证明补丁在最后一层 |
| 15 | commit 出来的镜像比预期大很多 | 可写层里有 pip 缓存 / triton 缓存 | commit 前 `rm -rf /root/.cache/pip /tmp/torchinductor_root`；实测 1.11GB → 804MB |
| 16 | `docker save` 几分钟 0 写入，以为卡死 | daemon 先在内部打包（约 90MB/s），完成后才落临时文件 | 看 `/proc/<dockerd-pid>/io` 的 `write_bytes` 增长；34GB 全程约 6.5 分钟 |
| 17 | `ls` 看不到目标 tar | save 先写 `.docker_temp_*` 再 rename | 正常现象，别中断 |
| 18 | 新机器 `docker run` 报 `librocm_smi64.so.2: cannot open` | 没挂驱动目录 | 必须 `-v /opt/hyhal:/opt/hyhal:ro` |
| 19 | 用 `du -sh` 比两机权重目录，结论「权重不同」，实际完全一致 | 目录总量含日志/缓存/临时文件 | 比**单个文件的字节数**：`stat -c %s config.json`、`stat -c %s *.safetensors` |
| 20 | 打包依赖目录后目标机少文件 | `cp -r dir/*` 漏掉隐藏文件与 `_soundfile*`、`trampoline` 这类命名 | 用 `cp -a src/. dst/`；打包清单用 `tar tzf` 反查 |
| 21 | 镜像能带走但服务跑不起来 | 权重、启动脚本、运行时参数（`--device=/dev/kfd`、`--ipc=host`、`-v`）都不在镜像里 | 交付物三件套：镜像 tar + 权重 + 启动命令（含全部 docker 参数） |
