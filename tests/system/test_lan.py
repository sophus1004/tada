"""웹 서버가 지정한 사설 대역만 열고 로컬 전용 주소를 구분하는지 검사한다."""

import socket
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError
from starlette.responses import PlainTextResponse

from tada.system import lan
from tada.system.config import Settings


def config(network):
    return Settings(_env_file=None, lan_network=network, port=8000)


@pytest.mark.parametrize(
    "network", ["0.0.0.0/0", "8.8.8.0/24", "127.0.0.0/8", "::/0", "192.168.50.3/24"]
)
def test_reject_broad_or_public_network(network):
    with pytest.raises(ValidationError):
        config(network)


def test_select_local_interfaces_only(monkeypatch):
    monkeypatch.setattr(
        lan.psutil,
        "net_if_addrs",
        lambda: {
            "en0": [
                SimpleNamespace(family=socket.AF_INET, address=address, netmask="255.255.255.0")
                for address in ("127.0.0.1", "192.168.10.2", "192.168.50.49", "192.168.50.30")
            ]
        },
    )
    assert not lan.addresses(config(""))
    assert not lan.addresses(config("192.168.0.0/16"))
    assert lan.addresses(config("192.168.50.0/24")) == ["192.168.50.30", "192.168.50.49"]


@pytest.mark.parametrize(
    ("peer", "headers", "status"),
    [
        ("192.168.50.88", {}, 200),
        ("192.168.50.88", {"origin": "http://192.168.50.49:8000"}, 200),
        ("192.168.50.88", {"host": "127.0.0.1:8000"}, 403),
        ("192.168.50.88", {"origin": "http://other.local"}, 403),
        ("192.168.51.1", {"x-forwarded-for": "192.168.50.88"}, 403),
    ],
)
async def test_restrict_real_client_and_origin(peer, headers, status):
    app = lan.LanAccess(PlainTextResponse("ok"), config("192.168.50.0/24"), {"192.168.50.49"})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 1234))
    ) as client:
        response = await client.post("http://192.168.50.49:8000/api", headers=headers)
    assert response.status_code == status


@pytest.mark.parametrize("ip", ["0.0.0.0", "127.0.0.1", "8.8.8.8", "::1", "10.0.0.0/8"])
def test_container_requires_explicit_private_lan_address(ip):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, tada_lan_ip=ip)


@pytest.mark.parametrize(
    ("port", "host", "path", "headers", "status"),
    [
        (8900, "127.0.0.1:8900", "/", {}, 200),
        (8900, "localhost:8900", "/readyz", {}, 200),
        (8900, "127.0.0.1:8900", "/auth/callback", {"sec-fetch-site": "cross-site"}, 200),
        (8900, "127.0.0.1:8900", "/api", {"sec-fetch-site": "cross-site"}, 403),
        (8900, "127.0.0.1:8900", "/api", {"origin": "http://example.com"}, 403),
        (8900, "example.com:8900", "/api", {}, 403),
        (8900, "192.168.50.49:8900", "/api", {}, 403),
        (18000, "192.168.50.49:8900", "/api", {"origin": "http://192.168.50.49:8900"}, 200),
        (18000, "127.0.0.1:8900", "/api", {"x-forwarded-for": "127.0.0.1"}, 403),
        (18000, "localhost:8900", "/api", {}, 403),
        (18000, "192.168.50.49:8900", "/auth/callback", {"sec-fetch-site": "cross-site"}, 403),
        (18001, "192.168.50.49:8900", "/", {}, 403),
    ],
)
async def test_container_keeps_local_and_lan_ports_separate(port, host, path, headers, status):
    app = lan.ContainerAccess(PlainTextResponse("ok"), 8900, "192.168.50.49")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        response = await client.get(
            f"http://172.17.0.2:{port}{path}", headers={"host": host, **headers}
        )
    assert response.status_code == status
