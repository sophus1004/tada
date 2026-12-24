"""네이티브와 Docker의 로컬 접속과 공유기 접속을 구분한다."""

import socket
from ipaddress import IPv4Address, IPv4Interface

import psutil
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from tada.system.config import LOOPBACK_HOST, Settings

# Docker의 LAN 포트는 로컬 포트와 분리한다. 포워딩 뒤에는 원래 IP를 알 수 없다.
CONTAINER_LAN_PORT = 18000


def addresses(settings: Settings) -> list[str]:
    """설정한 대역과 주소 및 넷마스크가 일치하는 인터페이스만 선택한다."""
    network = settings.lan_network
    if not network:
        return []
    hosts = set()
    for interfaces in psutil.net_if_addrs().values():
        for entry in interfaces:
            if entry.family == socket.AF_INET and entry.netmask:
                interface = IPv4Interface(f"{entry.address}/{entry.netmask}")
                if interface.network == network:
                    hosts.add(entry.address)
    return sorted(hosts)


class _WebAccess:
    def __init__(self, app: ASGIApp, port: int):
        self.app = app
        self.port = port

    def accepts(self, scope: Scope) -> bool:
        raise NotImplementedError

    def matches(self, scope: Scope, address: str, *, local: bool = False) -> bool:
        headers = Headers(scope=scope)
        host = address if self.port == 80 else f"{address}:{self.port}"
        page = scope["path"] == "/" or (local and scope["path"] == "/auth/callback")
        return (
            headers.getlist("host") == [host]
            and headers.getlist("origin") in ([], [f"http://{host}"])
            and (
                headers.get("sec-fetch-site", "none") in ("none", "same-origin")
                or (scope.get("method") == "GET" and page)
            )
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket") and not self.accepts(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("허용된 주소로 접속하세요.", status_code=403)(
                    scope, receive, send
                )
            return
        await self.app(scope, receive, send)


class ContainerAccess(_WebAccess):
    """로컬에만 게시한 포트와 선택적 LAN 포트에서 서로의 Host를 허용하지 않는다."""

    def __init__(self, app: ASGIApp, port: int, lan_ip: str | None):
        super().__init__(app, port)
        self.lan_ip = lan_ip

    def accepts(self, scope: Scope) -> bool:
        server = scope.get("server")
        if not server:
            return False
        if server[1] == self.port:
            return self.matches(scope, LOOPBACK_HOST, local=True) or self.matches(
                scope, "localhost"
            )
        return (
            server[1] == CONTAINER_LAN_PORT
            and self.lan_ip is not None
            and self.matches(scope, self.lan_ip)
        )


class LanAccess(_WebAccess):
    """직접 받은 연결 주소로 판단한다. 프록시에서 전달한 IP나 Host로 로컬 권한을 주지 않는다."""

    def __init__(self, app: ASGIApp, settings: Settings, allowed: set[str]):
        super().__init__(app, settings.port)
        self.network = settings.lan_network
        self.allowed = allowed

    def accepts(self, scope: Scope) -> bool:
        server = scope.get("server")
        peer = scope.get("client")
        if not server or not peer:
            return False
        if server[0] == LOOPBACK_HOST:
            return peer[0] == LOOPBACK_HOST
        if not self.network or server[0] not in self.allowed:
            return False
        try:
            if IPv4Address(peer[0]) not in self.network:
                return False
        except ValueError:
            return False
        return self.matches(scope, server[0])
