#!/usr/bin/env python3
"""Minimal password-auth SSH command runner (paramiko).

Usage:
    python rsh.py "<command>" [timeout_sec]

Env overrides: RHOST, RUSER, RPASS, RPORT
Prints stdout+stderr interleaved, exits with the remote exit status.
"""
from __future__ import annotations

import os
import sys
import time

import paramiko

HOST = os.environ.get("RHOST", "")
USER = os.environ.get("RUSER", "root")
PASS = os.environ.get("RPASS", "")  # 必须由环境变量提供，不落盘
PORT = int(os.environ.get("RPORT", "22"))


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: rsh.py '<command>' [timeout]", file=sys.stderr)
        return 2
    cmd = sys.argv[1]
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST,
        port=PORT,
        username=USER,
        password=PASS,
        timeout=20,
        banner_timeout=30,
        auth_timeout=30,
        allow_agent=False,
        look_for_keys=False,
    )
    transport = client.get_transport()
    if transport is not None:
        transport.set_keepalive(30)

    chan = client.get_transport().open_session()
    chan.get_pty(width=220, height=50)
    chan.exec_command(cmd)

    deadline = time.time() + timeout
    while True:
        if chan.recv_ready():
            sys.stdout.write(chan.recv(65536).decode("utf-8", "replace"))
            sys.stdout.flush()
        if chan.recv_stderr_ready():
            sys.stdout.write(chan.recv_stderr(65536).decode("utf-8", "replace"))
            sys.stdout.flush()
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
        if time.time() > deadline:
            print(f"\n[rsh] TIMEOUT after {timeout}s", file=sys.stderr)
            chan.close()
            client.close()
            return 124
        if not (chan.recv_ready() or chan.recv_stderr_ready()):
            time.sleep(0.05)

    status = chan.recv_exit_status()
    client.close()
    print(f"\n[rsh] exit={status}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
