"""모델 목록 테스트: 학습한 모델 줄(가장 좋은 버전 · 크기), 시스템 모델은 목록에 없음, 정리 계획(지우지 않는 것 · 남은 폴더 ·
받다 멈춘 파일), 정리(파일만 지우고 기록은 남김 · 그사이 바뀐 것은 건너뜀),
하나씩 지우기(체크포인트(기록은 남음) · 받아 둔 시스템 모델 · 토크나이저 · 막는 까닭),
모델째 지우기(모든 버전의 체크포인트만 · 기록까지, 학습 중 · 로드됨 · 다른 데이터셋의 자식 버전은 막음),
남길 체크포인트 수(데이터셋마다 · 나중에 줄이면 바로 지움 · 학습 중이면 끝날 때),
그래프(베이스 모델 · 부모 · 가장 좋은 버전 · 학습 중인 데이터셋 · 끝 버전만 기록 지우기)."""

import json
import os
import time

import pytest
from sqlalchemy import select

from tada.system import jobs, model_catalog, tokenizers, training
from tada.system.config import get_settings
from tada.system.exceptions import ConflictError, InvalidInputError, NotFoundError
from tada.system.models import (
    Dataset,
    HelperRun,
    HelperRunKind,
    HelperRunStatus,
    LoadedModel,
    ModelEval,
    TrainedModel,
    TrainingStatus,
)
from tests.system.helpers import FILE_BYTES, link_parent, make_trained_line, place_default_base


async def test_list_catalog_shows_one_row_per_dataset_with_the_best_version(db_session):
    # 준비: #1 파일 지움 · #2 가장 좋음 · #3
    dataset = await make_trained_line(
        db_session,
        "고객 문의",
        [(1, 0.90, False), (2, 0.95, True), (3, 0.93, True)],
    )

    # 실행
    catalog = await model_catalog.list_catalog(db_session, settings=get_settings())

    # 확인
    trained = [entry for entry in catalog.entries if entry.source == model_catalog.SOURCE_TRAINED]
    assert len(trained) == 1
    entry = trained[0]
    assert entry.key == f"trained:{dataset.id}"
    assert (entry.versions, entry.best_number, entry.best_score) == (3, 2, 0.95)
    assert entry.size_bytes == 2 * FILE_BYTES
    assert [use.role for use in entry.uses] == ["학습한 버전"]
    # 시스템 모델은 설정 › 시스템 모델에서 보므로 목록에 없다
    assert {entry.source for entry in catalog.entries} <= {"trained", "base", "tokenizer"}
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_cleanup_plan_keeps_top_versions_and_finds_leftovers(db_session):
    # 준비: 체크포인트는 2개까지 남김 · #1 남길 수 밖(파일 있음) · #2 가장 좋음 · #3 둘째 · #4 체크포인트를 지운 버전의 폴더 ·
    # 학습 중간 폴더 · 지운 데이터셋 폴더 · .part
    settings = get_settings()
    await training.set_keep_files(db_session, count=2)
    dataset = await make_trained_line(
        db_session,
        "고객 문의",
        [
            (1, 0.90, True),
            (2, 0.95, True),
            (3, 0.93, True),
            (4, 0.91, False),
        ],
    )
    training.model_folder(settings, dataset_id=dataset.id, number=4).mkdir(parents=True)
    (training.model_folder(settings, dataset_id=dataset.id, number=1).parent / "search").mkdir()
    orphan = training.model_folder(settings, dataset_id=dataset.id + 1_000, number=1)
    orphan.mkdir(parents=True)
    stale = settings.embedded_models_path / "bge-m3" / "model.safetensors.part"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"0" * FILE_BYTES)
    old = time.time() - model_catalog.PART_STALE_S - 60
    os.utime(stale, (old, old))
    fresh = settings.embedded_models_path / "laya" / "model.part"
    fresh.parent.mkdir(parents=True, exist_ok=True)
    fresh.write_bytes(b"0")

    # 실행
    plan = await model_catalog.cleanup_plan(db_session, settings=settings)

    # 확인
    groups = {group.key: group for group in plan.groups}
    assert [item.name for item in groups["versions"].items] == ["고객 문의 #1"]
    assert groups["versions"].items[0].why == "남길 버전 2개 밖"
    assert sorted(item.why for item in groups["folders"].items) == [
        "지운 데이터셋",
        "체크포인트를 지운 버전",
        "학습 중간 폴더",
    ]
    assert [item.key for item in groups["parts"].items] == [
        f"part:{stale.relative_to(settings.storage_path).as_posix()}"
    ]
    assert ("고객 문의 #2", "남길 버전 1/2") in plan.protected
    assert ("고객 문의 #3", "남길 버전 2/2") in plan.protected
    training.remove_dataset_models(settings, dataset_id=dataset.id)
    training.remove_dataset_models(settings, dataset_id=dataset.id + 1_000)
    stale.unlink()
    fresh.unlink()


async def test_cleanup_plan_skips_a_dataset_while_it_trains(db_session):
    # 준비: 남길 수(1)를 넘은 버전이 있지만 새 버전을 학습하는 중
    settings = get_settings()
    await training.set_keep_files(db_session, count=1)
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    db_session.add(
        TrainedModel(
            dataset_id=dataset.id,
            module="classification",
            number=3,
            status=TrainingStatus.RUNNING,
            base_model=training.BASE_MODEL_NAME,
            device="cpu",
        )
    )
    await db_session.commit()
    training.model_folder(settings, dataset_id=dataset.id, number=3).mkdir(parents=True)

    # 실행
    plan = await model_catalog.cleanup_plan(db_session, settings=settings)

    # 확인
    assert plan.items == []
    assert ("고객 문의 #1", "학습 중") in plan.protected
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_cleanup_plan_uses_each_datasets_own_keep_count(db_session):
    # 준비: 지난번 값은 1이지만 '규정'은 3개를 남기기로 정함 · '고객 문의'는 정한 적 없음
    settings = get_settings()
    await training.set_keep_files(db_session, count=1)
    kept = await make_trained_line(
        db_session, "규정", [(1, 0.90, True), (2, 0.95, True), (3, 0.93, True)]
    )
    await training.remember_keep_files(db_session, count=3, dataset_id=kept.id)
    # 데이터셋의 수를 적으면 지난번 값도 바뀌므로 다시 1로 둔다
    await training.set_keep_files(db_session, count=1)
    other = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    await db_session.commit()

    # 실행
    plan = await model_catalog.cleanup_plan(db_session, settings=settings)

    # 확인: '규정'은 셋 모두 남기고, '고객 문의'는 지난번 값(1)을 따른다
    assert [item.name for item in plan.items] == ["고객 문의 #1"]
    assert ("규정 #1", "남길 버전 3/3") in plan.protected
    training.remove_dataset_models(settings, dataset_id=kept.id)
    training.remove_dataset_models(settings, dataset_id=other.id)


async def test_keep_plan_shows_kept_held_and_removed_versions(db_session):
    # 준비: #1 0.90 · #2 0.95 · #3 0.93 · #4 0.91 로드됨, 체크포인트 넷
    settings = get_settings()
    dataset = await make_trained_line(
        db_session,
        "고객 문의",
        [
            (1, 0.90, True),
            (2, 0.95, True),
            (3, 0.93, True),
            (4, 0.91, True),
        ],
    )
    models = {
        model.number: model
        for model in await training.list_models(db_session, dataset_id=dataset.id)
    }
    db_session.add(LoadedModel(trained_model_id=models[4].id, device="cpu", port=18_011))
    await db_session.commit()

    # 실행
    plan = await model_catalog.keep_plan(
        db_session, settings=settings, dataset_id=dataset.id, count=2
    )

    # 확인: 점수 높은 버전 차례로 둘, 수 밖의 로드된 #4는 남기고 #1만 지움
    assert (plan.count, plan.saved, plan.deferred) == (2, training.DEFAULT_KEEP_FILES, False)
    assert [item.model.number for item in plan.keep] == [2, 3]
    assert [item.model.number for item in plan.held] == [4]
    assert [(item.model.number, item.size_bytes) for item in plan.remove] == [(1, FILE_BYTES)]
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_set_keep_files_removes_beyond_count_and_keeps_records(db_session):
    # 준비: 체크포인트 셋, 학습 준비에서 3개를 남기기로 정함
    settings = get_settings()
    dataset = await make_trained_line(
        db_session,
        "고객 문의",
        [(1, 0.90, True), (2, 0.95, True), (3, 0.93, True)],
    )
    dataset_id = dataset.id
    await training.remember_keep_files(db_session, count=3, dataset_id=dataset_id)
    await db_session.commit()
    updated_at = (await db_session.get(Dataset, dataset_id)).updated_at

    # 실행: 나중에 하나로 줄임
    result = await model_catalog.set_keep_files(
        db_session, settings=settings, dataset_id=dataset_id, count=1
    )

    # 확인: 점수가 가장 높은 #2만 남고 기록은 그대로, 데이터셋 수정 시각은 그대로(데이터가 아니다)
    assert (result.count, result.removed, result.freed_bytes, result.deferred) == (
        1,
        [3, 1],
        2 * FILE_BYTES,
        False,
    )
    assert await training.get_keep_files(db_session, dataset_id=dataset_id) == 1
    db_session.expire_all()
    models = await training.list_models(db_session, dataset_id=dataset_id)
    assert {model.number: model.folder is not None for model in models} == {
        1: False,
        2: True,
        3: False,
    }
    assert not training.model_folder(settings, dataset_id=dataset_id, number=1).exists()
    assert (await db_session.get(Dataset, dataset_id)).updated_at == updated_at
    training.remove_dataset_models(settings, dataset_id=dataset_id)


async def test_set_keep_files_only_saves_the_count_while_training(db_session):
    # 준비: 학습 에이전트가 도는 중
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    db_session.add(
        HelperRun(
            module="classification",
            dataset_id=dataset.id,
            status=HelperRunStatus.RUNNING,
            kind=HelperRunKind.TRAINING,
        )
    )
    await db_session.commit()

    # 실행
    result = await model_catalog.set_keep_files(
        db_session, settings=settings, dataset_id=dataset.id, count=1
    )

    # 확인: 수는 바뀌고 체크포인트는 학습이 끝날 때 지운다
    assert (result.removed, result.freed_bytes, result.deferred) == ([], 0, True)
    assert await training.get_keep_files(db_session, dataset_id=dataset.id) == 1
    assert training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_keep_plan_raises_not_found_or_invalid_input(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True)])

    # 실행 · 확인
    with pytest.raises(NotFoundError):
        await model_catalog.keep_plan(db_session, settings=settings, dataset_id=dataset.id + 1_000)
    with pytest.raises(InvalidInputError):
        await model_catalog.set_keep_files(
            db_session, settings=settings, dataset_id=dataset.id, count=21
        )
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_clean_removes_files_keeps_records_and_skips_protected_keys(db_session):
    # 준비: 체크포인트는 점수가 가장 높은 버전 하나만 남김
    settings = get_settings()
    await training.set_keep_files(db_session, count=1)
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    models = {
        model.number: model
        for model in await training.list_models(db_session, dataset_id=dataset.id)
    }

    # 실행: 남길 수 밖의 #1과 남길 #2를 함께 고름
    result = await model_catalog.clean(
        db_session,
        settings=settings,
        keys=[f"version:{models[1].id}", f"version:{models[2].id}", "part:없음"],
    )

    # 확인
    assert (result.removed, result.freed_bytes, result.skipped) == (1, FILE_BYTES, 2)
    await db_session.refresh(models[1])
    await db_session.refresh(models[2])
    assert models[1].folder is None
    assert models[2].folder is not None
    assert not training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
    assert (settings.storage_path / models[2].folder / "model.safetensors").is_file()
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_cleanup_plan_skips_folders_of_a_dataset_with_a_waiting_or_running_job(db_session):
    # 준비: 버전 기록이 생기기 전(메모리 확인 · 설정 찾기)의 학습 작업 폴더
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [])
    work = training.model_folder(settings, dataset_id=dataset.id, number=1).parent / "probe"
    work.mkdir(parents=True)
    await jobs.enqueue_job(
        db_session, module="classification", kind="train", params={}, dataset_id=dataset.id
    )
    await db_session.commit()

    # 실행
    plan = await model_catalog.cleanup_plan(db_session, settings=settings)

    # 확인
    assert plan.items == []
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_delete_version_files_frees_bytes_and_keeps_the_record(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])

    # 실행
    freed = await model_catalog.delete_version_files(
        db_session, settings=settings, dataset_id=dataset.id, number=1
    )

    # 확인
    assert freed == FILE_BYTES
    assert not training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
    model = await training.get_model(db_session, dataset_id=dataset.id, number=1)
    assert (model.folder, model.score) == (None, 0.90)
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_delete_version_files_raises_conflict_while_the_dataset_trains(db_session):
    # 준비: 버전 기록이 생기기 전의 학습 에이전트 실행(메모리 확인 · 설정 찾기)
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    db_session.add(
        HelperRun(
            module="classification",
            dataset_id=dataset.id,
            status=HelperRunStatus.RUNNING,
            kind=HelperRunKind.TRAINING,
        )
    )
    await db_session.commit()

    # 실행 · 확인
    with pytest.raises(ConflictError):
        await model_catalog.delete_version_files(
            db_session, settings=settings, dataset_id=dataset.id, number=1
        )
    assert training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_delete_model_files_removes_every_version_file_and_keeps_records(db_session):
    # 준비: 가장 좋은 버전까지 파일이 있는 모델
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.95, True), (2, 0.90, True)])

    # 실행
    freed = await model_catalog.delete_model_files(
        db_session, settings=settings, dataset_id=dataset.id
    )

    # 확인: 파일은 모두 지우고 버전 기록 · 점수는 남는다
    assert freed == 2 * FILE_BYTES
    assert not (settings.embedded_models_path / "trained" / str(dataset.id)).exists()
    models = list(
        await db_session.scalars(
            select(TrainedModel)
            .where(TrainedModel.dataset_id == dataset.id)
            .order_by(TrainedModel.number)
            .execution_options(populate_existing=True)
        )
    )
    assert [(m.number, m.folder, m.score) for m in models] == [(1, None, 0.95), (2, None, 0.90)]


async def test_delete_model_removes_every_record_and_keeps_the_numbering(db_session):
    # 준비: #1에서 이어 학습한 #2(같은 데이터셋 안의 자식은 함께 지운다)
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    await link_parent(db_session, child=(dataset.id, 2), parent=(dataset.id, 1))

    # 실행
    freed = await model_catalog.delete_model(db_session, settings=settings, dataset_id=dataset.id)

    # 확인: 버전 기록 · 파일이 없고, 다음 버전 번호는 #3부터
    assert freed == 2 * FILE_BYTES
    left = await db_session.scalars(
        select(TrainedModel).where(TrainedModel.dataset_id == dataset.id)
    )
    assert list(left) == []
    assert not (settings.embedded_models_path / "trained" / str(dataset.id)).exists()
    assert await training.next_number(db_session, dataset_id=dataset.id) == 3
    catalog = await model_catalog.list_catalog(db_session, settings=settings)
    assert f"trained:{dataset.id}" not in {entry.key for entry in catalog.entries}


async def test_delete_model_raises_conflict_while_training_or_loaded(db_session):
    # 준비: 로드된 버전이 있는 모델 · 학습이 도는 모델
    settings = get_settings()
    loaded = await make_trained_line(db_session, "로드됨", [(1, 0.90, True)])
    model = await _only_version(db_session, loaded.id)
    db_session.add(LoadedModel(trained_model_id=model.id, device="cpu", port=18_011))
    busy = await make_trained_line(db_session, "학습 중", [(1, 0.90, True)])
    db_session.add(
        HelperRun(
            module="classification",
            dataset_id=busy.id,
            status=HelperRunStatus.RUNNING,
            kind=HelperRunKind.TRAINING,
        )
    )
    await db_session.commit()

    # 실행 · 확인
    for dataset in (loaded, busy):
        with pytest.raises(ConflictError):
            await model_catalog.delete_model_files(
                db_session, settings=settings, dataset_id=dataset.id
            )
        with pytest.raises(ConflictError):
            await model_catalog.delete_model(db_session, settings=settings, dataset_id=dataset.id)
        assert training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
        training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_delete_model_raises_conflict_when_another_dataset_continues_from_it(db_session):
    # 준비: 다른 데이터셋의 버전이 이 모델의 #1에서 이어 학습했다
    settings = get_settings()
    parent = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True)])
    child = await make_trained_line(db_session, "상담 문의", [(1, 0.93, True)])
    await link_parent(db_session, child=(child.id, 1), parent=(parent.id, 1))

    # 실행 · 확인: 기록은 막고, 파일만 지우기는 된다
    with pytest.raises(ConflictError):
        await model_catalog.delete_model(db_session, settings=settings, dataset_id=parent.id)
    freed = await model_catalog.delete_model_files(
        db_session, settings=settings, dataset_id=parent.id
    )
    assert freed == FILE_BYTES
    training.remove_dataset_models(settings, dataset_id=child.id)


async def test_delete_model_raises_not_found_without_versions(db_session):
    # 준비: 학습한 버전이 없는 데이터셋
    dataset = Dataset(module="classification", name="버전 없음")
    db_session.add(dataset)
    await db_session.commit()

    # 실행 · 확인
    with pytest.raises(NotFoundError):
        await model_catalog.delete_model(db_session, settings=get_settings(), dataset_id=dataset.id)


async def test_delete_version_files_raises_not_found_when_the_number_is_missing(db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True)])

    # 실행 · 확인
    with pytest.raises(NotFoundError):
        await model_catalog.delete_version_files(
            db_session, settings=get_settings(), dataset_id=dataset.id, number=9
        )
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_delete_builtin_removes_downloaded_files(db_session):
    # 준비: 받아 둔 bge-m3
    settings = get_settings()
    folder = settings.embedded_models_path / "bge-m3"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"0" * FILE_BYTES)

    # 실행
    freed = await model_catalog.delete_builtin(db_session, settings=settings, key="bge-m3")

    # 확인
    assert freed == FILE_BYTES
    assert not folder.exists()


async def test_delete_builtin_raises_conflict_when_loaded(db_session, choose_embedded_models):
    # 준비
    choose_embedded_models(embedding="bge-m3")

    # 실행 · 확인
    with pytest.raises(ConflictError):
        await model_catalog.delete_builtin(db_session, settings=get_settings(), key="bge-m3")


async def test_delete_builtin_raises_not_found_for_an_unknown_model(db_session):
    # 실행 · 확인
    with pytest.raises(NotFoundError):
        await model_catalog.delete_builtin(db_session, settings=get_settings(), key="없음")


async def _only_version(db_session, dataset_id: int) -> TrainedModel:
    return (
        await db_session.scalars(select(TrainedModel).where(TrainedModel.dataset_id == dataset_id))
    ).one()


async def test_list_catalog_shows_downloaded_base_model_without_system_models(
    db_session, monkeypatch, tmp_path
):
    # 준비: 학습 베이스 bge-m3만 받아 두었다(시스템 모델 bge-m3는 받지 않음)
    folder = place_default_base(monkeypatch, tmp_path / "base")
    (folder / "model.safetensors").write_bytes(b"0" * FILE_BYTES)

    # 실행
    catalog = await model_catalog.list_catalog(db_session, settings=get_settings())

    # 확인: 베이스 모델은 따로 된 줄이다
    by_key = {entry.key: entry for entry in catalog.entries}
    base = by_key[f"base:{training.BASE_MODEL_NAME}"]
    assert (base.source, base.state, base.file_count) == ("base", "ready", 1)
    assert [use.role for use in base.uses] == ["학습 베이스"]
    assert base.size_bytes > FILE_BYTES
    assert not any(key.startswith("builtin:") for key in by_key)


async def test_delete_base_removes_files_but_raises_conflict_while_training(
    db_session, monkeypatch, tmp_path
):
    # 준비: 받아 둔 베이스 모델 · 학습이 도는 데이터셋
    folder = place_default_base(monkeypatch, tmp_path / "base")
    (folder / "model.safetensors").write_bytes(b"0" * FILE_BYTES)
    dataset = await make_trained_line(db_session, "학습 중", [(1, 0.9, False)])
    model = await _only_version(db_session, dataset.id)
    model.status = TrainingStatus.RUNNING
    await db_session.commit()

    # 실행: 학습이 도는 동안 → 학습이 끝난 뒤
    with pytest.raises(ConflictError):
        await model_catalog.delete_base(
            db_session, settings=get_settings(), name=training.BASE_MODEL_NAME
        )
    model.status = TrainingStatus.DONE
    await db_session.commit()
    freed = await model_catalog.delete_base(
        db_session, settings=get_settings(), name=training.BASE_MODEL_NAME
    )

    # 확인
    assert freed > FILE_BYTES
    assert not folder.exists()


async def test_delete_base_raises_not_found_before_download(db_session):
    # 실행 · 확인
    with pytest.raises(NotFoundError):
        await model_catalog.delete_base(
            db_session, settings=get_settings(), name=training.BASE_MODEL_NAME
        )


async def test_delete_system_bge_m3_is_allowed_while_training(db_session):
    # 준비: 시스템 모델 bge-m3 파일 · 학습이 도는 데이터셋(학습은 베이스 모델 폴더를 쓴다)
    settings = get_settings()
    folder = settings.embedded_models_path / "bge-m3"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"0" * FILE_BYTES)
    dataset = await make_trained_line(db_session, "학습 중", [(1, 0.9, False)])
    model = await _only_version(db_session, dataset.id)
    model.status = TrainingStatus.RUNNING
    await db_session.commit()

    # 실행
    freed = await model_catalog.delete_builtin(db_session, settings=settings, key="bge-m3")

    # 확인
    assert freed == FILE_BYTES
    assert not folder.exists()


def test_delete_tokenizer_removes_files_but_keeps_a_download_in_progress():
    # 준비
    settings = get_settings()
    path = tokenizers.tokenizer_path(settings, "Qwen/Qwen3-8B")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": {}}), encoding="utf-8")
    partial = path.with_name(f"{path.name}.abc.part")
    partial.write_bytes(b"0")

    # 실행
    freed = model_catalog.delete_tokenizer(settings, name="Qwen--Qwen3-8B")

    # 확인
    assert freed == len(json.dumps({"model": {}}))
    assert not path.exists()
    assert partial.exists()
    partial.unlink()
    path.parent.rmdir()


@pytest.mark.parametrize("name", ["..", ".", "없음"])
def test_delete_tokenizer_raises_not_found_outside_the_tokenizer_folder(name):
    # 준비
    settings = get_settings()
    (settings.embedded_models_path / tokenizers.TOKENIZERS_DIR_NAME).mkdir(
        parents=True, exist_ok=True
    )

    # 실행 · 확인
    with pytest.raises(NotFoundError):
        model_catalog.delete_tokenizer(settings, name=name)


async def test_read_graph_marks_best_versions_parents_and_busy_datasets(db_session):
    # 준비: 고객 #1 · #2(가장 좋음), 상담 #1은 고객 #2에서 이어 학습 · 상담은 학습 중
    settings = get_settings()
    customer = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, False)])
    consult = await make_trained_line(db_session, "상담 문의", [(1, 0.93, True)])
    await link_parent(db_session, child=(consult.id, 1), parent=(customer.id, 2))
    db_session.add(
        HelperRun(
            module="classification",
            dataset_id=consult.id,
            status=HelperRunStatus.RUNNING,
            kind=HelperRunKind.TRAINING,
        )
    )
    await db_session.commit()

    # 실행
    graph = await model_catalog.read_graph(db_session, settings=settings)

    # 확인
    assert [(root.name, root.source) for root in graph.roots] == [
        (training.BASE_MODEL_NAME, "default")
    ]
    by_key = {(v.dataset_name, v.model.number): v for v in graph.versions}
    assert by_key[("고객 문의", 2)].is_best
    assert by_key[("고객 문의", 2)].size_bytes == 0
    assert by_key[("상담 문의", 1)].model.parent_id == by_key[("고객 문의", 2)].model.id
    assert graph.busy_dataset_ids == [consult.id]
    for dataset in (customer, consult):
        training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_delete_version_raises_conflict_when_a_child_continues_from_it(db_session):
    # 준비: #1에서 이어 학습한 #2
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    await link_parent(db_session, child=(dataset.id, 2), parent=(dataset.id, 1))

    # 실행 · 확인
    with pytest.raises(ConflictError):
        await model_catalog.delete_version(
            db_session, settings=settings, dataset_id=dataset.id, number=1
        )
    assert training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_delete_version_removes_an_end_version_and_its_files(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])

    # 실행
    freed = await model_catalog.delete_version(
        db_session, settings=settings, dataset_id=dataset.id, number=1
    )

    # 확인
    assert freed == FILE_BYTES
    assert not training.model_folder(settings, dataset_id=dataset.id, number=1).exists()
    numbers = [
        model.number for model in await training.list_models(db_session, dataset_id=dataset.id)
    ]
    assert numbers == [2]
    training.remove_dataset_models(settings, dataset_id=dataset.id)


@pytest.mark.parametrize("status", ["queued", "running"])
async def test_evaluation_protects_checkpoint_until_finished(db_session, status):
    settings = get_settings()
    dataset = await make_trained_line(db_session, "평가 대기", [(1, 0.8, True), (2, 0.95, True)])
    model = await training.get_model(db_session, dataset_id=dataset.id, number=1)
    item = ModelEval(
        dataset_id=dataset.id,
        model_id=model.id,
        base_model=model.base_model,
        device="cpu",
        module="classification",
        status=status,
        targets=["split:1"],
    )
    db_session.add(item)
    await db_session.commit()
    plan = await model_catalog.keep_plan(
        db_session, settings=settings, dataset_id=dataset.id, count=1
    )
    assert [v.model.id for v in plan.held] == [model.id]
    with pytest.raises(ConflictError, match="평가"):
        await model_catalog.delete_version_files(
            db_session, settings=settings, dataset_id=dataset.id, number=1
        )
    await model_catalog.set_keep_files(
        db_session, settings=settings, dataset_id=dataset.id, count=1
    )
    await model_catalog.prune_checkpoints(db_session, settings=settings, dataset_id=dataset.id)
    assert model.folder is not None
    item.status = "done"
    await db_session.commit()
    await model_catalog.prune_checkpoints(db_session, settings=settings, dataset_id=dataset.id)
    assert model.folder is None
