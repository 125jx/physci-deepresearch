#!/bin/sh
set -eu
# Docker supplies only loopback. This relay forwards CONNECT to the private
# Unix socket. The host gateway owns and enforces the allowlist.
socat TCP-LISTEN:8123,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/run/physci-egress.sock &
relay_pid=$!
python3 - "$relay_pid" <<'PY'
import os
import socket
import sys
import time

for _ in range(30):
    os.kill(int(sys.argv[1]), 0)
    try:
        with socket.create_connection(("127.0.0.1", 8123), timeout=0.1):
            break
    except OSError:
        time.sleep(0.1)
else:
    raise SystemExit("The local egress relay did not start.")
PY
export HTTP_PROXY=http://127.0.0.1:8123 HTTPS_PROXY=http://127.0.0.1:8123
export http_proxy="$HTTP_PROXY" https_proxy="$HTTPS_PROXY"
export ALL_PROXY="$HTTP_PROXY" all_proxy="$HTTP_PROXY"
export NO_PROXY= no_proxy=
exec "$@"
