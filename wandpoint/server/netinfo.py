"""LAN address discovery."""

from __future__ import annotations

import ipaddress
import socket


def primary_lan_ip() -> str:
    """IP of the interface that routes to the internet (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def all_lan_ips() -> list[str]:
    """Primary LAN IP first, then other private IPv4 addresses of this host."""
    found: list[str] = []
    primary = primary_lan_ip()
    if primary != "127.0.0.1":
        found.append(primary)
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except socket.gaierror:
        infos = []
    for info in infos:
        ip = str(info[4][0])
        addr = ipaddress.ip_address(ip)
        if addr.is_loopback or addr.is_link_local or not addr.is_private:
            continue
        if ip not in found:
            found.append(ip)
    return found


def hostname() -> str:
    return socket.gethostname()
