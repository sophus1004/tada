"""작업 실행기 프로세스를 실행한다: python -m tada.worker [--slot 번호]

설정 · 로그 · storage · DB · pgvector · 테이블 버전을 확인한 뒤 번호 자리 잡기(번호마다 하나만 뜨게) · 끊긴 작업 되살리기 ·
임베딩 서버 확인 · (실행기 가운데 하나만) 정리 · 처음이면 내장 예시 넣기를 하고, 종료할 때까지 대기열에서 작업을 하나씩
꺼내 처리한다. 실행기 여럿이 함께 돌며, 같은 데이터셋의 작업은 넣은 순서대로 하나씩 돈다(jobs.claim_next_job).
평소에는 관리 프로세스(uv run tada)가 번호를 주어 띄운다. 번호 없이 손으로 띄우면 빈 번호를 잡는다.
종료하라는 신호를 받으면 새 작업을 꺼내지 않고, 하던 작업을 끝낸 뒤 종료한다.

임베딩 연결은 system_connections에서 몇 초마다 다시 읽는다. 화면에서 연결을 저장하면
다시 실행하지 않아도 곧 새 연결로 확인하고, 처음 보는 모델이면 등록한다.
"""

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from tada.modules.classification import examples as classification_examples
from tada.modules.classification import jobs as classification_jobs
from tada.modules.classification import service as classification_service
from tada.modules.evaluation import examples as evaluation_examples
from tada.modules.evaluation import jobs as evaluation_jobs
from tada.modules.evaluation import service as evaluation_service
from tada.modules.generation import examples as generation_examples
from tada.modules.generation import jobs as generation_jobs
from tada.modules.generation import service as generation_service
from tada.modules.retrieval import examples as retrieval_examples
from tada.modules.retrieval import jobs as retrieval_jobs
from tada.modules.retrieval import service as retrieval_service
from tada.studio import jobs as studio_jobs
from tada.system import (
    base_models,
    connections,
    embedded_models,
    embedded_serving,
    embedding,
    examples,
    exports,
    jobs,
    training,
)
from tada.system.checks import check_database, check_storage
from tada.system.config import get_settings
from tada.system.connections import ConnectionCheck
from tada.system.db import dispose_engine, get_sessionmaker, init_engine
from tada.system.exceptions import StartupError
from tada.system.logging import report_startup_error, setup_logging
from tada.system.models import ConnectionRole, Job

logger = logging.getLogger("tada.worker")

LABEL = "작업 실행기"

# 대기열이 비었을 때 다시 볼 때까지 쉬는 시간(초)
POLL_INTERVAL_S = 1.0

# 다른 실행기가 죽어 남긴 작업을 되살리고 정리할 때가 됐는지 보는 간격(초). 죽은 번호를 관리 프로세스가
# 다시 띄우지 않을 때(너무 자주 멈춤) 남은 작업을 살아 있는 실행기가 이어 받게.
MAINTENANCE_INTERVAL_S = 60.0

# 임베딩 연결(system_connections)을 다시 읽는 간격(초). 화면에서 바꾼 연결을 이만큼 안에 알아챈다.
CONNECTION_POLL_INTERVAL_S = 5.0

# 임베딩 서버에 붙지 못했을 때 같은 연결로 다시 확인하는 간격(초)
EMBEDDING_RECHECK_INTERVAL_S = 60.0

# 연결이 없을 때의 확인 결과
NOT_CONNECTED = ConnectionCheck(ok=False, detail="미연결")

# 작업 처리 함수: 꺼낸 작업 한 줄을 받아 처리한다.
JobHandler = Callable[[Job], Awaitable[None]]

# (모듈, 작업 종류)별 처리 함수. 모듈을 더하면 그 모듈의 jobs.HANDLERS를 여기에 한 줄씩 더한다
# (모듈을 붙이는 세 곳 가운데 하나).
HANDLERS: dict[tuple[str, str], JobHandler] = {
    # 시스템: 학습 베이스 모델 받기 · 내장 모델 받기(데이터셋 없음)
    (jobs.SYSTEM_MODULE, base_models.DOWNLOAD_JOB_KIND): base_models.run_download_job,
    (jobs.SYSTEM_MODULE, embedded_serving.DOWNLOAD_JOB_KIND): embedded_serving.run_download_job,
    **classification_jobs.HANDLERS,  # 분류: 가져오기 · 의미 지도 · 에이전트
    **retrieval_jobs.HANDLERS,  # 검색: 가져오기 · 뜻 분석 · 에이전트 · 질의 만들기 · 오답 찾기 · 내보내기
    **generation_jobs.HANDLERS,  # 생성: 가져오기 · 뜻 분석 · 에이전트 · 내보내기
    **evaluation_jobs.HANDLERS,  # 평가: 가져오기 · 분석 · 에이전트 · 내보내기
    **studio_jobs.HANDLERS,  # 스튜디오: 워크플로우 짜기(LLM, 데이터셋 없음)
}

# (모듈, 작업 종류)별 뒷정리 함수. 너무 여러 번 끊겨 실패로 둔 작업을 모듈에 알려,
# 모듈이 자기 기록(예: 가져오기 상태)도 실패로 맞추고 반쯤 한 일을 지우게 한다.
FAILURE_HANDLERS: dict[tuple[str, str], JobHandler] = {
    **classification_jobs.FAILURE_HANDLERS,  # 분류: 가져오기 · 의미 지도 · 에이전트
    **retrieval_jobs.FAILURE_HANDLERS,  # 검색
    **generation_jobs.FAILURE_HANDLERS,  # 생성
    **evaluation_jobs.FAILURE_HANDLERS,  # 평가
    **studio_jobs.FAILURE_HANDLERS,  # 스튜디오
}


# 모듈마다 처음 실행할 때 한 번 넣는 내장 예시 (모듈 이름 → 그 모듈의 examples.install_all).
# 모듈을 더하면 한 줄 더한다(모듈을 붙이는 곳 가운데 작업 실행기 쪽).
FIRST_RUN_EXAMPLES: dict[str, Callable[[AsyncSession], Awaitable[int]]] = {
    # 분류: 백과 문장 주제 · 문의 의도
    classification_service.MODULE_NAME: classification_examples.install_all,
    # 검색: 백과 문서 · 질문과 지문 · 질의와 오답 · 회사 규정과 FAQ
    retrieval_service.MODULE_NAME: retrieval_examples.install_all,
    # 생성: 지시 따르기 SFT · 고객 상담 대화
    generation_service.MODULE_NAME: generation_examples.install_all,
    # 평가: 상담 에이전트 실행 기록 · 사내 검색 에이전트
    evaluation_service.MODULE_NAME: evaluation_examples.install_all,
}


@dataclass(frozen=True)
class EmbeddingState:
    """작업 실행기가 마지막으로 확인한 임베딩 연결."""

    # 확인한 연결의 (주소, 모델). 연결이 없었으면 None.
    target: tuple[str, str | None] | None

    # 확인 결과
    check: ConnectionCheck

    # 확인한 시각 (time.monotonic)
    checked_at: float


def _listen_for_stop(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    """종료하라는 신호를 받으면 stop을 켜고, 종료하는 중이라고 적는다(모델 받기가 보고 바로 멈춘다).

    Mac · Linux: SIGINT · SIGTERM(런처가 보낸다). Windows는 이벤트 루프가 신호를 받지 못해 signal.signal로 받고,
    런처는 Ctrl+Break(SIGBREAK)로 종료하라고 알린다.
    """

    def on_stop() -> None:
        jobs.mark_stopping()
        stop.set()

    if sys.platform != "win32":
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, on_stop)
        return

    def on_signal(_signum: int, _frame: object) -> None:
        loop.call_soon_threadsafe(on_stop)

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        signal.signal(getattr(signal, name), on_signal)


async def run(slot: int | None = None) -> int:
    """작업 실행기를 실행하고, 종료할 때까지 작업을 처리한다. 실행할 때 확인에서 멈추면 1을 돌려준다.

    slot은 관리 프로세스가 준 번호다. 그 번호를 다른 실행기가 잡고 있으면 띄우지 않고 0으로 끝낸다.
    """
    stop = asyncio.Event()
    _listen_for_stop(asyncio.get_running_loop(), stop)
    label = _label(slot)

    try:
        settings = get_settings()
        setup_logging(settings, process=_log_name(slot), label=label)
        logger.info(settings.describe())
        check_storage(settings)
        engine = init_engine(statement_timeout_ms=None)
        await check_database(engine, settings)
    except StartupError as error:
        report_startup_error(error, label=label)
        await dispose_engine()
        return 1

    lock_conn = await engine.connect()
    held: int | None = None
    try:
        held = await _take_slot(lock_conn, slot)
        # 잠금은 연결에 붙어 있으므로 트랜잭션을 닫아도 남는다. 열린 트랜잭션을 오래 두지 않게 닫는다.
        await lock_conn.commit()
        if held is None:
            logger.info(
                "%s · 다른 실행기가 이 번호를 쓰고 있습니다. 새로 띄우지 않고 끝냅니다.", label
            )
            return 0
        label = _label(held)

        await _recover(restarted_slot=held)
        embedding_state = await _check_embedding(quiet=False)
        await _maintain(lock_conn, first_run=True)
        async with get_sessionmaker()() as session:
            queued = await jobs.count_queued(session)
        logger.info(
            "%s · 준비됐습니다. 대기 작업 %d건 · 임베딩: %s",
            label,
            queued,
            embedding_state.check.detail,
        )
        await _work(stop, embedding_state, slot=held, lock_conn=lock_conn)
    except StartupError as error:
        report_startup_error(error, label=label)
        return 1
    finally:
        await _close_lock(lock_conn, slot=held)
        await dispose_engine()

    logger.info("%s · 종료했습니다.", label)
    return 0


def _label(slot: int | None) -> str:
    """로그 · 터미널에 보이는 이름: '작업 실행기 2'. 번호를 모르면 '작업 실행기'."""
    return LABEL if slot is None else f"{LABEL} {slot}"


def _log_name(slot: int | None) -> str:
    """로그 파일 이름(storage/logs/<이름>.log). 실행기마다 따로 써서, 날마다 돌릴 때 서로 엉키지 않게."""
    return "worker" if slot is None else f"worker-{slot}"


async def _take_slot(lock_conn: AsyncConnection, slot: int | None) -> int | None:
    """번호 자리를 잡는다. 번호를 주면 그 번호만, 안 주면 빈 번호를 작은 것부터. 잡은 번호, 못 잡으면 None."""
    if slot is None:
        return await jobs.acquire_free_worker_slot(lock_conn)
    if await jobs.try_acquire_worker_lock(lock_conn, slot=slot):
        return slot
    return None


async def _check_embedding(
    *, quiet: bool, transport: httpx.AsyncBaseTransport | None = None
) -> EmbeddingState:
    """저장된 임베딩 연결을 읽어 확인하고, 되면 모델을 등록한다. 예외를 내지 않는다.

    같은 이름의 모델이 다른 차원으로 등록돼 있으면 실패로 두고 계속 돈다(멈추지 않는다).
    """
    async with get_sessionmaker()() as session:
        connection = await connections.get_connection(session, role=ConnectionRole.EMBEDDING)
        if connection is None:
            if not quiet:
                logger.info("임베딩: 미연결. 화면의 설정 › 시스템 모델에서 등록하면 이어서 합니다.")
            return EmbeddingState(target=None, check=NOT_CONNECTED, checked_at=time.monotonic())

        target = (connection.base_url, connection.model)
        result = await embedding.check_embedding(session, connection, transport=transport)
        dim = result.facts.get("dim")
        if result.ok and isinstance(dim, int) and connection.model:
            await embedding.register_model(session, name=connection.model, dim=dim)
            logger.info("임베딩 서버: 연결됨 · %s · %s", connection.model, result.detail)
        elif not quiet:
            _log_embedding_failure(connection.base_url, result.detail)
    return EmbeddingState(target=target, check=result, checked_at=time.monotonic())


def _log_embedding_failure(base_url: str, detail: str) -> None:
    """임베딩 확인이 실패한 것을 남긴다. 내장 모델이면 로드하는 동안(불러오는 중)이라 경고로 두지 않는다."""
    is_embedded = embedded_models.chosen_model(ConnectionRole.EMBEDDING) is not None
    if is_embedded:
        logger.info("임베딩: 내장 모델을 준비하는 중입니다(%s). 준비되면 이어서 합니다.", detail)
        return
    logger.warning("임베딩 서버: 실패 · %s · %s", base_url, detail)


async def _refresh_embedding(
    state: EmbeddingState, *, transport: httpx.AsyncBaseTransport | None = None
) -> EmbeddingState:
    """연결이 바뀌었거나, 실패한 뒤 1분이 지났으면 다시 확인한다. 아니면 그대로 둔다."""
    async with get_sessionmaker()() as session:
        connection = await connections.get_connection(session, role=ConnectionRole.EMBEDDING)
    target = None if connection is None else (connection.base_url, connection.model)
    is_changed = target != state.target
    is_retry_due = (
        target is not None
        and not state.check.ok
        and time.monotonic() - state.checked_at >= EMBEDDING_RECHECK_INTERVAL_S
    )
    if not is_changed and not is_retry_due:
        return state
    # 바뀐 연결은 결과를 로그에 남긴다. 같은 연결을 다시 시도할 때는 되었을 때만 남긴다.
    return await _check_embedding(quiet=not is_changed, transport=transport)


async def _recover(*, restarted_slot: int | None = None) -> None:
    """죽은 실행기가 남긴 작업을 되살린다. 너무 여러 번 끊긴 작업은 모듈에 넘겨 뒷정리한다.

    restarted_slot: 막 자리를 잡은 번호. 같은 번호로 돌다 죽은 실행기의 작업도 되살린다.
    """
    async with get_sessionmaker()() as session:
        recovered = await jobs.recover_interrupted_jobs(session, restarted_slot=restarted_slot)
    if recovered.requeued or recovered.failed:
        logger.info(
            "끊긴 작업을 되살렸습니다: 다시 대기 %d건, 실패 처리 %d건.",
            recovered.requeued,
            len(recovered.failed),
        )
    for job in recovered.failed:
        await _clean_up_failed(job)


async def _maintain(lock_conn: AsyncConnection, *, first_run: bool = False) -> None:
    """한 번만 할 일: 하루가 지났으면 정리 작업, 실행할 때(first_run)는 처음이면 내장 예시 넣기.

    실행기 가운데 정리 잠금을 잡은 하나만 한다. 다른 실행기가 하고 있으면 건너뛴다.
    """
    if not await jobs.try_acquire_maintenance_lock(lock_conn):
        await lock_conn.commit()
        return
    await lock_conn.commit()
    try:
        await _clean_if_due()
        if first_run:
            await _install_first_run_examples()
    finally:
        with contextlib.suppress(Exception):  # 잠금 연결이 끊겼으면 잠금도 이미 풀렸다.
            await jobs.release_maintenance_lock(lock_conn)
            await lock_conn.commit()


async def _clean_if_due() -> None:
    """하루가 지났으면 정리 작업을 돈다. 실패해도 실행을 막지 않는다(다음에 다시 한다)."""
    try:
        async with get_sessionmaker()() as session:
            if await jobs.is_cleanup_due(session):
                cleaned = await jobs.run_cleanup(session)
                deleted_exports = await exports.discard_expired_exports(session)
                deleted_models = await training.discard_orphan_models(
                    session, settings=get_settings()
                )
                await session.commit()
                logger.info(
                    "정리 작업을 마쳤습니다: 오래된 작업 기록 %d건 · 가져오지 않은 올린 파일 %d개 · "
                    "보관 기간이 지난 내보낸 파일 %d개 · 지운 데이터셋의 모델 폴더 %d개 삭제.",
                    cleaned.deleted_jobs,
                    cleaned.deleted_uploads,
                    deleted_exports,
                    deleted_models,
                )
    except Exception:  # 정리는 실패해도 실행을 막지 않는다. 다음에 다시 한다.
        logger.warning("정리 작업을 하지 못했습니다. 다음에 다시 합니다.", exc_info=True)


async def _install_first_run_examples() -> int:
    """모듈마다 처음 실행할 때 딱 한 번 그 모듈의 내장 예시를 넣는다(외부 · 내장 DB 모두, 가져오기 작업으로). 넣기 시작한 수.

    표시(system_flags)는 모듈마다 있어, 한 번 한 모듈은 예시를 지워도 다시 넣지 않고 나중에 붙은 모듈은 그 모듈만 넣는다.
    그 모듈의 데이터셋이 이미 있으면 쓰던 모듈이라 넣지 않고 표시만 남긴다. 실패한 모듈은 표시를 남기지 않아
    다음에 실행할 때 다시 한다(실행은 막지 않는다).
    """
    started = 0
    for module, install_all in FIRST_RUN_EXAMPLES.items():
        try:
            async with get_sessionmaker()() as session:
                if await examples.is_first_run_done(session, module=module):
                    continue
                is_fresh = not await examples.has_any_dataset(session, module=module)
                if is_fresh:
                    started += await install_all(session)
                await examples.mark_first_run_done(session, module=module)
                await session.commit()
        except Exception:
            logger.warning(
                "%s 내장 예시를 넣지 못했습니다. 다음에 실행할 때 다시 합니다.",
                module,
                exc_info=True,
            )
    if started:
        logger.info("처음 실행해서 내장 예시 %d개를 넣습니다(가져오기 작업).", started)
    return started


async def _clean_up_failed(job: Job) -> None:
    """실패로 둔 작업을 그 모듈의 뒷정리 함수에 넘긴다. 뒷정리가 실패해도 실행은 막지 않는다."""
    clean_up = FAILURE_HANDLERS.get((job.module, job.kind))
    if clean_up is None:
        return
    try:
        await clean_up(job)
    except Exception:  # 뒷정리 하나가 실패해도 작업 실행기는 실행돼야 한다. 로그로 알린다.
        logger.exception("작업 %d (%s.%s)을 뒷정리하지 못했습니다.", job.id, job.module, job.kind)


async def _work(
    stop: asyncio.Event,
    embedding_state: EmbeddingState,
    *,
    slot: int,
    lock_conn: AsyncConnection,
) -> None:
    """종료할 때까지 대기열에서 작업을 하나씩 꺼내 처리한다. 사이사이 임베딩 연결 · 되살릴 작업 · 정리를 본다.

    종료하라는 신호는 작업과 작업 사이에 본다(하던 작업은 끝까지 한다).
    """
    last_connection_poll = time.monotonic()
    last_maintenance = time.monotonic()
    while not stop.is_set():
        is_poll_due = time.monotonic() - last_connection_poll >= CONNECTION_POLL_INTERVAL_S
        if is_poll_due:
            embedding_state = await _refresh_embedding(embedding_state)
            last_connection_poll = time.monotonic()
        is_maintenance_due = time.monotonic() - last_maintenance >= MAINTENANCE_INTERVAL_S
        if is_maintenance_due:
            await _recover()
            await _maintain(lock_conn)
            last_maintenance = time.monotonic()

        async with get_sessionmaker()() as session:
            job = await jobs.claim_next_job(session, worker=slot)
        if job is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=POLL_INTERVAL_S)
            continue
        await _handle(job)


async def _handle(job: Job) -> None:
    """작업 하나를 처리 함수에 넘긴다. 처리 함수가 없거나 실패하면 작업을 실패로 끝낸다."""
    handler = HANDLERS.get((job.module, job.kind))
    if handler is None:
        message = (
            f"처리할 수 없는 작업 종류입니다: {job.module}.{job.kind}. 프로그램을 업데이트하세요."
        )
        logger.warning("작업 %d: %s", job.id, message)
        async with get_sessionmaker()() as session:
            await jobs.fail_job(session, job_id=job.id, message=message)
        return
    try:
        await handler(job)
    except Exception:  # 처리 함수의 실패가 작업 실행기 전체를 멈추지 않게 한다.
        logger.exception("작업 %d (%s.%s)이 실패했습니다.", job.id, job.module, job.kind)
        async with get_sessionmaker()() as session:
            await jobs.fail_job(
                session, job_id=job.id, message="작업 중 오류가 났습니다. 로그를 확인하세요."
            )


async def _close_lock(lock_conn: AsyncConnection, *, slot: int | None) -> None:
    """작업 실행기 자리를 내놓고 잠금 연결을 닫는다."""
    with contextlib.suppress(Exception):  # 종료할 때 DB가 먼저 사라졌어도 조용히 끝낸다.
        if slot is not None:
            await jobs.release_worker_lock(lock_conn, slot=slot)
            await lock_conn.commit()
        await lock_conn.close()


def main(argv: list[str] | None = None) -> int:
    """작업 실행기를 실행한다. --slot으로 번호를 받는다(관리 프로세스가 준다)."""
    parser = argparse.ArgumentParser(prog="python -m tada.worker", description="TADA 작업 실행기")
    parser.add_argument(
        "--slot",
        type=int,
        choices=range(1, jobs.MAX_WORKERS + 1),
        metavar=f"1~{jobs.MAX_WORKERS}",
        help="작업 실행기 번호. 주지 않으면 빈 번호를 잡는다.",
    )
    args = parser.parse_args(argv)
    return asyncio.run(run(args.slot))


if __name__ == "__main__":
    sys.exit(main())
