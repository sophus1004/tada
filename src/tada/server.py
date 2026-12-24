"""API 서버 프로세스를 실행한다: python -m tada.server [--reload]

실행하기 전에 설정 · 로그 · storage · DB · pgvector · 테이블 버전을 확인하고,
기본 주소는 127.0.0.1이다. Docker 이미지는 컨테이너 안에서 별도 소켓을 연다. 평소에는 런처(uv run tada)가 이것을 띄운다.
"""

import argparse
import asyncio
import logging
import os
import sys
from contextlib import ExitStack
from socket import AF_INET, SO_REUSEADDR, SOCK_STREAM, SOL_SOCKET, socket

import uvicorn

from tada.system.checks import check_database, check_storage
from tada.system.config import LOOPBACK_HOST, Settings, get_settings
from tada.system.db import dispose_engine, init_engine
from tada.system.exceptions import StartupError
from tada.system.lan import CONTAINER_LAN_PORT, ContainerAccess, LanAccess, addresses
from tada.system.logging import report_startup_error, setup_logging

logger = logging.getLogger("tada.server")

LABEL = "API"

# 종료할 때 받은 요청을 마치기까지 기다리는 최대 시간(초)
GRACEFUL_SHUTDOWN_S = 10


def main(argv: list[str] | None = None) -> int:
    """API 서버를 실행한다. 실행할 때 확인에서 멈추면 1을 돌려준다."""
    parser = argparse.ArgumentParser(prog="python -m tada.server", description="TADA API 서버")
    parser.add_argument("--reload", action="store_true", help="코드가 바뀌면 다시 띄운다 (개발용)")
    args = parser.parse_args(argv)

    try:
        settings = get_settings()
        setup_logging(settings, process="api", label=LABEL)
        logger.info(settings.describe())
        check_storage(settings)
        asyncio.run(_check_database(settings))
    except StartupError as error:
        report_startup_error(error, label=LABEL)
        return 1

    logger.info(
        "확인을 마쳤습니다. http://%s:%d 에서 요청을 받기 시작합니다.", LOOPBACK_HOST, settings.port
    )
    # 이미지에서만 지정한다. 네이티브 .env의 HOST 제한과 내부 프로세스 주소는 그대로 둔다.
    if os.environ.get("TADA_CONTAINER") == "true":
        _serve_container(settings)
        return 0
    if settings.lan_network and not args.reload:
        _serve_with_lan(settings)
        return 0
    # log_config=None: uvicorn이 로그 설정을 덮어쓰지 않게 해서, 오류도 같은 모양으로 남긴다.
    uvicorn.run(
        "tada.main:app",
        host=LOOPBACK_HOST,
        port=settings.port,
        reload=args.reload,
        log_config=None,
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )
    return 0


def _serve_container(settings: Settings) -> None:
    """Docker가 명시적으로 게시한 포트에서 웹 요청만 받는다. DB와 모델은 공개하지 않는다."""
    from tada.main import app

    lan_ip = str(settings.tada_lan_ip) if settings.tada_lan_ip else None
    ports = [settings.port]
    if lan_ip:
        if CONTAINER_LAN_PORT in range(settings.port, settings.port + 3):
            raise StartupError("공유기 접속 시 TADA_PORT는 17998~18000 이외의 번호를 사용하세요.")
        ports.append(CONTAINER_LAN_PORT)
        logger.warning("공유기 접속 http://%s:%d (로그인 없음)", lan_ip, settings.port)
    config = uvicorn.Config(
        ContainerAccess(app, settings.port, lan_ip),
        proxy_headers=False,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )
    with ExitStack() as stack:
        sockets = []
        for port in ports:
            listener = stack.enter_context(socket(AF_INET, SOCK_STREAM))
            listener.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
            listener.bind(("0.0.0.0", port))
            sockets.append(listener)
        uvicorn.Server(config).run(sockets=sockets)


def _serve_with_lan(settings: Settings) -> None:
    """실제 연결된 공유기 주소와 루프백에만 같은 웹 앱을 연다."""
    from tada.main import app

    with ExitStack() as stack:
        sockets = []
        for host in [LOOPBACK_HOST, *addresses(settings)]:
            listener = stack.enter_context(socket(AF_INET, SOCK_STREAM))
            if sys.platform != "win32":
                listener.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
            try:
                listener.bind((host, settings.port))
            except OSError:
                if host == LOOPBACK_HOST:
                    raise
                logger.warning("공유기 주소 %s에 연결할 수 없습니다.", host)
                continue
            sockets.append(listener)
        allowed = {s.getsockname()[0] for s in sockets[1:]}
        if not allowed:
            logger.warning("설정에 맞는 공유기 주소가 없어 이 PC에서만 접속할 수 있습니다.")
        config = uvicorn.Config(
            LanAccess(app, settings, allowed),
            host=LOOPBACK_HOST,
            port=settings.port,
            proxy_headers=False,
            log_config=None,
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
        )
        uvicorn.Server(config).run(sockets=sockets)


async def _check_database(settings: Settings) -> None:
    """DB 연결, pgvector, 테이블 버전을 본다. 서버는 다른 이벤트 루프에서 돌므로 엔진을 닫고 끝낸다."""
    try:
        await check_database(init_engine(), settings)
    finally:
        await dispose_engine()


if __name__ == "__main__":
    sys.exit(main())
