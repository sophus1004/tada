"""작업 실행기 테스트: 임베딩 연결 확인(DB에서 연결을 읽고, 모델을 등록하고, 차원이 바뀌어도 멈추지 않는다),
처음 실행할 때 한 번만 하는 내장 예시 넣기, 번호 자리 잡기, 정리를 실행기 하나만 하기."""

import pytest
from sqlalchemy import delete, func, select

from tada import worker
from tada.modules.classification import examples as classification_examples
from tada.modules.evaluation import examples as evaluation_examples
from tada.modules.generation import examples as generation_examples
from tada.modules.retrieval import examples as retrieval_examples
from tada.system import connections as connections_service
from tada.system import datasets as datasets_service
from tada.system import examples as examples_service
from tada.system import jobs
from tada.system.db import get_engine
from tada.system.models import ConnectionRole, Dataset, EmbeddingModel, Flag

# 모든 모듈의 내장 예시
ALL_EXAMPLES = (
    *classification_examples.EXAMPLES,
    *retrieval_examples.EXAMPLES,
    *generation_examples.EXAMPLES,
    *evaluation_examples.EXAMPLES,
)
from tests.system.helpers import EMBEDDING_MODEL, EMBEDDING_URL, embedding_transport


async def _save_embedding(db_session, *, model: str = EMBEDDING_MODEL) -> None:
    await connections_service.save_connection(
        db_session, role=ConnectionRole.EMBEDDING, base_url=EMBEDDING_URL, model=model
    )


async def test_check_embedding_reports_not_connected_when_nothing_is_saved(db_session):
    # 실행
    state = await worker._check_embedding(quiet=False, transport=embedding_transport())

    # 확인
    assert state.target is None
    assert state.check.detail == "미연결"


async def test_check_embedding_registers_model_from_saved_connection(db_session):
    # 준비
    await _save_embedding(db_session)

    # 실행
    state = await worker._check_embedding(quiet=False, transport=embedding_transport(dim=8))

    # 확인
    models = list(await db_session.scalars(select(EmbeddingModel)))
    assert state.check.ok
    assert state.target == (EMBEDDING_URL, EMBEDDING_MODEL)
    assert [(model.name, model.dim) for model in models] == [(EMBEDDING_MODEL, 8)]


async def test_check_embedding_keeps_running_when_dimension_changes(db_session):
    # 준비
    await _save_embedding(db_session)
    await worker._check_embedding(quiet=False, transport=embedding_transport(dim=8))

    # 실행
    state = await worker._check_embedding(quiet=False, transport=embedding_transport(dim=4))

    # 확인
    assert not state.check.ok
    assert state.check.detail == "차원 불일치 · 등록 8 · 지금 4"


async def test_refresh_embedding_picks_up_saved_connection_without_restart(db_session):
    # 준비
    transport = embedding_transport(dim=8)
    state = await worker._check_embedding(quiet=False, transport=transport)
    await _save_embedding(db_session)

    # 실행
    refreshed = await worker._refresh_embedding(state, transport=transport)
    unchanged = await worker._refresh_embedding(refreshed, transport=transport)

    # 확인
    assert refreshed.check.ok
    assert unchanged is refreshed
    assert len(transport.requests) == 1


async def test_install_first_run_examples_adds_every_example_only_once(db_session):
    # 실행: 처음 실행할 때와 다시 실행할 때
    first = await worker._install_first_run_examples()
    second = await worker._install_first_run_examples()

    # 확인: 처음에만 모든 모듈의 예시를 가져오기로 넣고, 모듈마다 한 번 했다는 표시를 남긴다.
    names = set(await db_session.scalars(select(Dataset.name)))
    assert (first, second) == (len(ALL_EXAMPLES), 0)
    assert names == {example.name for example in ALL_EXAMPLES}
    for module in worker.FIRST_RUN_EXAMPLES:
        assert await db_session.get(Flag, examples_service.first_run_flag(module)) is not None


async def test_install_first_run_examples_does_not_bring_back_deleted_examples(db_session):
    # 준비: 처음 실행해서 넣은 예시를 사람이 모두 지웠다.
    await worker._install_first_run_examples()
    await db_session.execute(delete(Dataset))
    await db_session.commit()

    # 실행
    started = await worker._install_first_run_examples()

    # 확인
    assert started == 0
    assert await db_session.scalar(select(func.count()).select_from(Dataset)) == 0


async def test_install_first_run_examples_leaves_module_in_use_alone(db_session):
    # 준비: 예시 넣기 전부터 분류 데이터셋이 있던 DB
    await datasets_service.create_dataset(db_session, module="classification", name="쓰던 데이터")
    await db_session.commit()

    # 실행
    await worker._install_first_run_examples()

    # 확인: 쓰던 분류에는 예시를 넣지 않고 표시만 남기고(뒤에 지워도 넣지 않는다), 다른 모듈은 넣는다.
    classification = list(
        await db_session.scalars(select(Dataset.name).where(Dataset.module == "classification"))
    )
    others = set(
        await db_session.scalars(select(Dataset.name).where(Dataset.module != "classification"))
    )
    assert classification == ["쓰던 데이터"]
    assert others == {
        example.name
        for example in (
            *retrieval_examples.EXAMPLES,
            *generation_examples.EXAMPLES,
            *evaluation_examples.EXAMPLES,
        )
    }
    assert await db_session.get(Flag, examples_service.first_run_flag("classification")) is not None


async def test_install_first_run_examples_adds_only_module_added_later(db_session):
    # 준비: 분류 · 검색 · 평가만 있던 때 처음 실행을 마쳤고, 예시는 사람이 지웠다. 그 뒤 생성 모듈이 붙었다.
    for module in ("classification", "retrieval", "evaluation"):
        await examples_service.mark_first_run_done(db_session, module=module)
    await db_session.commit()

    # 실행
    started = await worker._install_first_run_examples()

    # 확인: 새로 붙은 생성의 예시만 넣는다.
    names = set(await db_session.scalars(select(Dataset.name)))
    assert started == len(generation_examples.EXAMPLES)
    assert names == {example.name for example in generation_examples.EXAMPLES}


# ---------- 번호 · 한 번만 할 일 ----------


async def test_take_slot_takes_given_slot_or_smallest_free_one(db_session):
    # 준비
    engine = get_engine()
    async with engine.connect() as first, engine.connect() as second, engine.connect() as third:
        # 실행
        given = await worker._take_slot(first, 3)
        taken_again = await worker._take_slot(second, 3)
        free = await worker._take_slot(third, None)
        for conn, slot in ((first, 3), (third, 1)):
            await jobs.release_worker_lock(conn, slot=slot)

    # 확인
    assert (given, taken_again, free) == (3, None, 1)


def test_main_rejects_slot_out_of_range():
    # 실행 · 확인
    with pytest.raises(SystemExit):
        worker.main(["--slot", "9"])


async def test_maintain_skips_cleanup_while_another_worker_holds_the_lock(db_session):
    # 준비: 다른 실행기가 정리 잠금을 잡고 있다
    engine = get_engine()
    async with engine.connect() as other, engine.connect() as mine:
        await jobs.try_acquire_maintenance_lock(other)

        # 실행
        await worker._maintain(mine)
        skipped = await jobs.is_cleanup_due(db_session)
        await jobs.release_maintenance_lock(other)
        await worker._maintain(mine)
        done = not await jobs.is_cleanup_due(db_session)

    # 확인: 잡고 있는 동안은 건너뛰고, 풀린 뒤에는 이 실행기가 한다
    assert skipped
    assert done
