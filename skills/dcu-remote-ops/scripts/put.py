#!/usr/bin/env python3
"""Upload a local file to the remote host via SFTP.

Usage: python put.py <local_path> <remote_path>

单个小文件用这个；GB 级目录/模型/镜像先本地 tar 再传，别指望 SFTP 递归。
"""
from __future__ import annotations

import os
import sys

import paramiko

HOST = os.environ.get("RHOST", "")
USER = os.environ.get("RUSER", "root")
PASS = os.environ.get("RPASS", "")  # 必须由环境变量提供，不落盘
PORT = int(os.environ.get("RPORT", "22"))


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: put.py <local> <remote>", file=sys.stderr)
        return 2
    if not HOST or not PASS:
        print("RHOST / RPASS 未设置（凭据只走环境变量）", file=sys.stderr)
        return 2
    local, remote = sys.argv[1], sys.argv[2]
    if not os.path.exists(local):
        print(f"local not found: {local}", file=sys.stderr)
        return 2
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST, port=PORT, username=USER, password=PASS,
        timeout=20, banner_timeout=30, auth_timeout=30,
        allow_agent=False, look_for_keys=False,
    )
    sftp = client.open_sftp()
    sftp.put(local, remote)
    st = sftp.stat(remote)
    local_size = os.path.getsize(local)
    print(f"uploaded {remote} ({st.st_size} bytes)")
    sftp.close()
    client.close()
    # 字节数必须一致，这是「传坏了」最早的信号
    if st.st_size != local_size:
        print(f"[put] SIZE MISMATCH local={local_size} remote={st.st_size}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
