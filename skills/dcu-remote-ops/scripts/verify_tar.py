#!/usr/bin/env python3
"""校验 docker save 出来的镜像 tar —— 不 load 也能回答「补丁到底在不在里面」。

Usage:
    python verify_tar.py <image.tar> [--grep KW]... [--list] [--max-read-mb 4]

做四件事：
  1. 读 manifest.json：RepoTags / 层数 / 总字节数
  2. config blob 内容寻址校验：sha256(内容) 必须等于文件名
  3. 定位**最后一层**（通常是 docker commit 增量层），列出其新增文件
  4. 对每个 --grep 关键词，在最后一层的文本文件里搜，打印命中文件与行号

为什么比 docker load 好：26GB 的 tar load 要几分钟且污染本地镜像库，
这里只解析索引 + 读最后一个小层，几十秒出结论。

Exit: 0 全通；1 有失败项；2 参数/文件问题
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile

TEXT_EXT = {".py", ".txt", ".sh", ".json", ".md", ".cfg", ".ini", ".yaml", ".yml", ""}


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0
    return str(n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tar")
    ap.add_argument("--grep", action="append", default=[], help="要查的关键词，可多次")
    ap.add_argument("--list", action="store_true", help="列出最后一层全部文件")
    ap.add_argument("--max-read-mb", type=int, default=4, help="单个文件最大读取体积")
    args = ap.parse_args()

    fails = 0
    try:
        tar = tarfile.open(args.tar, "r:*")
    except Exception as e:
        print(f"打不开 {args.tar}: {e}", file=sys.stderr)
        return 2

    with tar:
        try:
            manifest = json.loads(tar.extractfile("manifest.json").read())
        except Exception as e:
            print(f"[FAIL] 无 manifest.json（不是 docker save 产物？）: {e}", file=sys.stderr)
            return 2

        m0 = manifest[0]
        tags = m0.get("RepoTags") or ["<none>"]
        layers = m0.get("Layers", [])
        config = m0.get("Config", "")

        print("== 镜像 ==")
        print(f"tags     : {', '.join(tags)}")
        print(f"layers   : {len(layers)}")
        print(f"config   : {config}")
        print(f"tar size : {human(__import__('os').path.getsize(args.tar))}")

        # ② config blob 内容寻址校验
        print("\n== config blob 校验 ==")
        cfg_name = config.split("/")[-1]
        try:
            blob = tar.extractfile(cfg_name).read()
            digest = hashlib.sha256(blob).hexdigest()
            expect = cfg_name.rsplit(".", 1)[0]
            if digest == expect:
                print(f"[OK] sha256(内容) == 文件名 ({digest[:16]}…)")
            else:
                print(f"[FAIL] sha256 不匹配 expect={expect[:16]}… got={digest[:16]}…")
                fails += 1
            cfg = json.loads(blob)
            env = cfg.get("config", {}).get("Env", []) or []
            hit = [e for e in env if e.split("=")[0] in ("DTK_VERSION", "HYHAL_PATH", "HIP_VISIBLE_DEVICES")]
            if hit:
                print("env      : " + " | ".join(hit))
        except Exception as e:
            print(f"[FAIL] 读 config 失败: {e}")
            fails += 1

        if not layers:
            print("[FAIL] manifest 无 Layers")
            return 1

        # ③ 最后一层
        last = layers[-1]
        print(f"\n== 最后一层（通常是 commit 增量层） ==")
        print(f"layer    : {last}")
        names: list[str] = []
        try:
            inner = tarfile.open(fileobj=tar.extractfile(last), mode="r:*")
            with inner:
                members = inner.getmembers()
                names = [m.name for m in members if m.isfile()]
                print(f"files    : {len(names)}，解压后 {human(sum(m.size for m in members))}")
                if args.list:
                    for n in names[:300]:
                        print("  " + n)
                    if len(names) > 300:
                        print(f"  … 还有 {len(names)-300} 个")

                # ④ 关键词搜索（只读文本类小文件）
                for kw in args.grep:
                    hits = []
                    for m in members:
                        if not m.isfile() or m.size > args.max_read_mb * 1024 * 1024:
                            continue
                        ext = __import__("os").path.splitext(m.name)[1].lower()
                        if ext not in TEXT_EXT:
                            continue
                        try:
                            content = inner.extractfile(m).read().decode("utf-8", "replace")
                        except Exception:
                            continue
                        if kw in content:
                            line = next((i + 1 for i, l in enumerate(content.splitlines()) if kw in l), 0)
                            hits.append(f"{m.name}:{line}")
                    if hits:
                        print(f"[OK] '{kw}' 命中 {len(hits)} 处: " + ", ".join(hits[:5]))
                    else:
                        print(f"[FAIL] '{kw}' 在最后一层未命中 —— 补丁没进镜像")
                        fails += 1
        except Exception as e:
            print(f"[FAIL] 读最后一层失败: {e}")
            fails += 1

    print("\n== 结论 ==")
    if fails:
        print(f"{fails} 项失败：先确认补丁是否真的 commit 进容器，再 save")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
