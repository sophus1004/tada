"""선택한 로컬 서브넷에서만 DENT 웹 서버를 함께 사용한다."""

import socket
from ipaddress import IPv4Address, IPv4Interface

import psutil
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from dent.system.config import LOOPBACK_HOST, Settings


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


class LanAccess:
    """직접 받은 연결 주소로 판단한다. 프록시에서 전달한 IP나 Host로 로컬 권한을 주지 않는다."""

    def __init__(self, app: ASGIApp, settings: Settings, allowed: set[str]):
        self.app = app
        self.network = settings.lan_network
        self.port = settings.port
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
        headers = Headers(scope=scope)
        host = server[0] if self.port == 80 else f"{server[0]}:{self.port}"
        return (
            headers.getlist("host") == [host]
            and headers.get("origin", f"http://{host}") == f"http://{host}"
            and (
                headers.get("sec-fetch-site", "none") in ("none", "same-origin")
                or (scope.get("method") == "GET" and scope["path"] == "/")
            )
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket") and not self.accepts(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("허용된 공유기 주소로 접속하세요.", status_code=403)(
                    scope, receive, send
                )
            return
        await self.app(scope, receive, send)
