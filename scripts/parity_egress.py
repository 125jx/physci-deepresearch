"""Expose a per-run hostname allowlist over a private Unix HTTPS proxy socket."""

import argparse
import base64
import http.client
import ipaddress
import os
import re
import select
import socket
import socketserver
from pathlib import Path
from urllib.parse import unquote, urlsplit


HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,62}\Z")
CONNECT = re.compile(rb"CONNECT ([a-zA-Z0-9.-]+):443 HTTP/1\.[01]\r\n\Z")
HEADER_LIMIT = 8192


def allowed(host, rules):
    return any(host == rule or (rule.startswith("*.") and host.endswith(rule[1:])) for rule in rules)


def direct_connection(host):
    for family, kind, proto, _, address in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(address[0]).is_global:
            continue
        peer = socket.socket(family, kind, proto)
        peer.settimeout(15)
        try:
            peer.connect(address)
            return peer
        except OSError:
            peer.close()
    raise OSError("No reachable public destination")


def upstream_connection(host, proxy):
    peer = socket.create_connection((proxy.hostname, proxy.port or 80), timeout=15)
    with_auth = ""
    if proxy.username is not None:
        credentials = f"{unquote(proxy.username)}:{unquote(proxy.password or '')}".encode()
        with_auth = "Proxy-Authorization: Basic " + base64.b64encode(credentials).decode("ascii") + "\r\n"
    try:
        peer.sendall(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n{with_auth}\r\n".encode("ascii"))
        with http.client.HTTPResponse(peer, method="CONNECT") as response:
            response.begin()
            if response.status != 200:
                raise OSError("Upstream proxy rejected CONNECT")
        return peer
    except (OSError, http.client.HTTPException):
        peer.close()
        raise


def relay(client, peer):
    for channel in (client, peer):
        channel.settimeout(30)
    while readable := select.select((client, peer), (), (), 300)[0]:
        for source in readable:
            data = source.recv(65536)
            if not data:
                return
            target = peer if source is client else client
            target.sendall(data)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(10)
        line = self.rfile.readline(HEADER_LIMIT)
        if not line:
            return
        match = CONNECT.fullmatch(line)
        host = match[1].decode("ascii").lower() if match else ""
        if not HOST.fullmatch(host) or not allowed(host, self.server.rules):
            print(f"denied {host or '<invalid request>'}", flush=True)
            self.reply("403 Forbidden")
            return
        remaining = HEADER_LIMIT - len(line)
        while remaining > 0:
            line = self.rfile.readline(remaining)
            if line == b"\r\n":
                break
            if not line:
                return
            remaining -= len(line)
        else:
            self.reply("400 Bad Request")
            return

        try:
            proxy = self.server.upstream
            peer = upstream_connection(host, proxy) if proxy else direct_connection(host)
        except (OSError, http.client.HTTPException):
            print(f"upstream failure {host}", flush=True)
            self.reply("502 Bad Gateway")
            return

        with peer:
            print(f"allowed {host}", flush=True)
            self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            relay(self.request, peer)

    def reply(self, status):
        self.wfile.write(f"HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())


class Gateway(socketserver.ThreadingUnixStreamServer):
    # Keep the logs free of connection contents and upstream proxy credentials.
    def handle_error(self, request, client_address):
        print("proxy connection closed or timed out", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--hosts", type=Path, required=True)
    parser.add_argument("--predictor-base-url", required=True)
    args = parser.parse_args()

    endpoint = urlsplit(args.predictor_base_url)
    if (endpoint.scheme != "https" or not HOST.fullmatch(endpoint.hostname or "")
            or endpoint.port not in (None, 443)
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
        parser.error("Use an HTTPS Predictor endpoint on port 443 without credentials, query, or fragment.")
    rules = set(args.hosts.read_text(encoding="utf-8").split())
    if not rules or any(not HOST.fullmatch(rule.removeprefix("*.")) for rule in rules):
        parser.error("Invalid academic host allowlist.")
    upstream = os.getenv("PHYSCI_EGRESS_UPSTREAM_PROXY")
    if upstream is None:
        upstream = os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
    proxy = urlsplit(upstream) if upstream else None
    if proxy and (proxy.scheme != "http" or not proxy.hostname or proxy.path not in ("", "/")
                  or proxy.query or proxy.fragment):
        parser.error("The optional upstream proxy must be an HTTP CONNECT proxy.")
    os.umask(0o077)
    with Gateway(str(args.socket), Handler) as server:
        server.rules = rules | {endpoint.hostname}
        server.upstream = proxy
        server.serve_forever()


if __name__ == "__main__":
    main()
