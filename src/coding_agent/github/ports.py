from __future__ import annotations

import socket


class PortAllocationError(RuntimeError):
    """Raised when no available host port can be found."""


def is_port_available(port: int, *, host: str = "127.0.0.1") -> bool:
    if port <= 0 or port > 65535:
        return False

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def allocate_host_port(preferred: int, *, host: str = "127.0.0.1", max_tries: int = 100) -> int:
    for offset in range(max_tries):
        candidate = preferred + offset
        if candidate > 65535:
            break
        if is_port_available(candidate, host=host):
            return candidate
    raise PortAllocationError(f"no available port found near {preferred}")
