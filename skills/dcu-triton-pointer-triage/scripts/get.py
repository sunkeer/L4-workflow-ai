#!/usr/bin/env python3
"""Download a remote file via SFTP. Usage: python get.py <remote> <local>"""
from __future__ import annotations

import os
import sys

import paramiko

HOST = os.environ.get("RHOST", "")
USER = os.environ.get("RUSER", "root")
PASS = os.environ.get("RPASS", "")  # 必须由环境变量提供，不落盘


def main() -> int:
    remote, local = sys.argv[1], sys.argv[2]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=PASS, timeout=20,
                   allow_agent=False, look_for_keys=False)
    sftp = client.open_sftp()
    sftp.get(remote, local)
    st = os.stat(local)
    print(f"downloaded {remote} -> {local} ({st.st_size} bytes)")
    sftp.close()
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
