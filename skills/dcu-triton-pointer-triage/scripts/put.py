#!/usr/bin/env python3
"""Upload a local file to the remote host via SFTP.

Usage: python put.py <local_path> <remote_path>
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
    local, remote = sys.argv[1], sys.argv[2]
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
    print(f"uploaded {remote} ({st.st_size} bytes)")
    sftp.close()
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
