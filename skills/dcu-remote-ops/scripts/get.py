#!/usr/bin/env python3
"""Download a remote file via SFTP. Usage: python get.py <remote> <local>"""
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
        print("usage: get.py <remote> <local>", file=sys.stderr)
        return 2
    if not HOST or not PASS:
        print("RHOST / RPASS 未设置（凭据只走环境变量）", file=sys.stderr)
        return 2
    remote, local = sys.argv[1], sys.argv[2]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=20,
                   banner_timeout=30, auth_timeout=30,
                   allow_agent=False, look_for_keys=False)
    sftp = client.open_sftp()
    remote_size = sftp.stat(remote).st_size
    sftp.get(remote, local)
    sftp.close()
    client.close()
    local_size = os.path.getsize(local)
    print(f"downloaded {remote} -> {local} ({local_size} bytes)")
    if local_size != remote_size:
        print(f"[get] SIZE MISMATCH remote={remote_size} local={local_size}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
