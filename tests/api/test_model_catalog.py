"""모델 목록 API 테스트: 목록 · 버전 줄 · 남길 체크포인트 수 · 정리 계획 · 정리 · 하나씩 지우기 · 모델째 지우기 · 그래프(버전 기록은 끝 버전만 · 리더보드 지표 · 데이터 지문),
규칙 위반(404 · 409 · 422)."""

from fastapi import status

from tada.api import model_catalog as models_api
from tada.main import app
from tada.system import devices, training
from tada.system.config import get_settings
from tada.system.devices import Device
from tests.system.helpers import (
    FILE_BYTES,
    link_parent,
    make_loadable_line,
    make_trained_line,
    trained_server_transport,
)

API = "/api/v1/models"


async def test_get_catalog_returns_trained_rows_and_totals(client, db_session):
    # 준비: 체크포인트는 점수가 가장 높은 버전 하나만 남김(#1은 정리할 수 있음)
    await client.put(f"{API}/settings", json={"keep_files": 1})
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])

    # 실행
    response = await client.get(API)

    # 확인
    assert response.status_code == status.HTTP_200_OK
    body = response.json()
    trained = [entry for entry in body["entries"] if entry["source"] == "trained"]
    assert trained[0]["name"] == "고객 문의"
    assert (trained[0]["best_number"], trained[0]["best_score"]) == (2, 0.95)
    assert body["cleanable_bytes"] == FILE_BYTES
    assert body["free_bytes"] > 0
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_get_trained_line_returns_versions_newest_first(client, db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, False), (2, 0.95, True)])

    # 실행
    response = await client.get(f"{API}/trained/{dataset.id}")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    versions = response.json()["versions"]
    assert [(v["number"], v["is_best"], v["has_files"]) for v in versions] == [
        (2, True, True),
        (1, False, False),
    ]
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_get_trained_line_returns_404_when_dataset_is_missing(client, db_session):
    # 실행
    response = await client.get(f"{API}/trained/999")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


async def test_cleanup_removes_chosen_files(client, db_session):
    # 준비: 체크포인트는 점수가 가장 높은 버전 하나만 남김
    await client.put(f"{API}/settings", json={"keep_files": 1})
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    plan = (await client.get(f"{API}/cleanup")).json()
    keys = [item["key"] for group in plan["groups"] for item in group["items"]]

    # 실행
    response = await client.post(f"{API}/cleanup", json={"keys": keys})

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"removed": 1, "freed_bytes": FILE_BYTES, "skipped": 0}
    assert (await client.get(f"{API}/cleanup")).json()["groups"] == []
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_model_settings_keeps_three_files_by_default_and_rejects_out_of_range(
    client, db_session
):
    # 실행
    first = await client.get(f"{API}/settings")
    saved = await client.put(f"{API}/settings", json={"keep_files": 5})
    too_many = await client.put(f"{API}/settings", json={"keep_files": 21})

    # 확인
    assert first.json() == {"keep_files": 3, "min_keep_files": 1, "max_keep_files": 20}
    assert saved.json()["keep_files"] == 5
    assert too_many.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert too_many.json() == {"detail": "남길 체크포인트 수는 1~20입니다."}
    assert (await client.get(f"{API}/settings")).json()["keep_files"] == 5


async def test_keep_plan_previews_and_put_removes_checkpoints_beyond_count(client, db_session):
    # 준비: 체크포인트 셋(#2 점수가 가장 높음)
    dataset = await make_trained_line(
        db_session,
        "고객 문의",
        [(1, 0.90, True), (2, 0.95, True), (3, 0.93, True)],
    )

    # 실행
    preview = await client.get(f"{API}/trained/{dataset.id}/keep", params={"count": 2})
    saved = await client.put(f"{API}/trained/{dataset.id}/keep", json={"keep_files": 2})
    line = await client.get(f"{API}/trained/{dataset.id}")

    # 확인
    assert preview.status_code == status.HTTP_200_OK
    body = preview.json()
    assert (body["count"], body["saved"], body["keep_files_range"]) == (2, 3, [1, 20])
    assert [item["number"] for item in body["keep"]] == [2, 3]
    assert [item["number"] for item in body["remove"]] == [1]
    assert (body["freed_bytes"], body["deferred"]) == (FILE_BYTES, False)
    assert saved.json() == {
        "count": 2,
        "removed": [1],
        "freed_bytes": FILE_BYTES,
        "deferred": False,
    }
    assert line.json()["keep_files"] == 2
    assert {item["number"]: item["has_files"] for item in line.json()["versions"]} == {
        1: False,
        2: True,
        3: True,
    }
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_keep_plan_returns_404_or_422(client, db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True)])

    # 실행
    missing = await client.get(f"{API}/trained/{dataset.id + 1_000}/keep")
    too_few = await client.get(f"{API}/trained/{dataset.id}/keep", params={"count": 0})
    too_many = await client.put(f"{API}/trained/{dataset.id}/keep", json={"keep_files": 21})

    # 확인
    assert missing.status_code == status.HTTP_404_NOT_FOUND
    assert too_few.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert too_many.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert too_many.json() == {"detail": "남길 체크포인트 수는 1~20입니다."}
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_cleanup_returns_422_when_no_keys_are_given(client, db_session):
    # 실행
    response = await client.post(f"{API}/cleanup", json={"keys": []})

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_delete_version_files_returns_freed_bytes(client, db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])

    # 실행
    response = await client.delete(f"{API}/trained/{dataset.id}/1/files")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"freed_bytes": FILE_BYTES}
    line = (await client.get(f"{API}/trained/{dataset.id}")).json()
    assert [(v["number"], v["has_files"]) for v in line["versions"]] == [(2, True), (1, False)]
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_delete_version_files_removes_even_the_best_version(client, db_session):
    # 준비: 버전 하나뿐(가장 좋은 버전)
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True)])

    # 실행
    response = await client.delete(f"{API}/trained/{dataset.id}/1/files")

    # 확인: 대표로 막지 않는다(확인 창이 한 번 더 묻는다)
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"freed_bytes": FILE_BYTES}
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_get_graph_returns_roots_and_versions_with_parents(client, db_session):
    # 준비: 고객 #2(가장 좋은 버전)에서 이어 학습한 상담 #1
    customer = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    consult = await make_trained_line(db_session, "상담 문의", [(1, 0.93, True)])
    await link_parent(db_session, child=(consult.id, 1), parent=(customer.id, 2))

    # 실행
    response = await client.get(f"{API}/graph")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    body = response.json()
    assert body["roots"] == [{"name": training.BASE_MODEL_NAME, "source": "default"}]
    by_name = {(v["dataset_name"], v["number"]): v for v in body["versions"]}
    parent = by_name[("고객 문의", 2)]
    assert by_name[("상담 문의", 1)]["parent_id"] == parent["id"]
    assert (parent["is_best"], parent["parent_id"]) == (True, None)
    assert body["busy_dataset_ids"] == []
    for dataset in (customer, consult):
        training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_get_graph_returns_board_memory_curve_and_data_key_of_each_version(
    client, db_session
):
    # 준비: 분류 학습이 적은 지표 · 최대 메모리 · 데이터 지문
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.95, False)])
    model = await training.get_model(db_session, dataset_id=dataset.id, number=1)
    board = [{"name": "Accuracy", "value": 0.96}, {"name": "F1", "value": 0.95}, {"name": "깨짐"}]
    model.metrics = {
        "board": board,
        "peak_bytes": 8_200_000_000,
        "seconds": 372.0,
        "curve": {"train": [1.9, 0.8], "valid": [1.4, 0.36]},
        "best_epochs": [2, 3, 2],
    }
    model.data_key = "7c1e0a9b3d2f4e5a"
    await db_session.commit()

    # 실행
    response = await client.get(f"{API}/graph")

    # 확인: 모양이 맞지 않는 지표 칸은 건너뛴다
    assert response.status_code == status.HTTP_200_OK
    version = response.json()["versions"][0]
    assert version["board"] == [{"name": "Accuracy", "value": 0.96}, {"name": "F1", "value": 0.95}]
    assert (version["peak_bytes"], version["seconds"]) == (8_200_000_000, 372.0)
    assert version["data_key"] == "7c1e0a9b3d2f4e5a"
    assert version["curve"] == {"train": [1.9, 0.8], "valid": [1.4, 0.36], "best_epoch": 2}


async def test_delete_version_removes_an_end_version_from_the_graph(client, db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])

    # 실행
    response = await client.delete(f"{API}/trained/{dataset.id}/1")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"freed_bytes": FILE_BYTES}
    versions = (await client.get(f"{API}/graph")).json()["versions"]
    assert [v["number"] for v in versions] == [2]
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_delete_version_returns_409_when_a_child_continues_from_it(client, db_session):
    # 준비: #1에서 이어 학습한 #2
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])
    await link_parent(db_session, child=(dataset.id, 2), parent=(dataset.id, 1))

    # 실행
    response = await client.delete(f"{API}/trained/{dataset.id}/1")

    # 확인
    assert response.status_code == status.HTTP_409_CONFLICT
    assert response.json() == {
        "detail": "이어 학습한 자식 버전이 있는 버전은 지울 수 없습니다. 자식 버전을 먼저 지우세요."
    }
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_delete_model_files_then_records_returns_freed_bytes(client, db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True), (2, 0.95, True)])

    # 실행: 파일만 → 기록까지
    files = await client.delete(f"{API}/trained/{dataset.id}/files")
    line = await client.get(f"{API}/trained/{dataset.id}")
    records = await client.delete(f"{API}/trained/{dataset.id}")
    catalog = await client.get(API)

    # 확인
    assert files.status_code == status.HTTP_200_OK
    assert files.json() == {"freed_bytes": 2 * FILE_BYTES}
    assert [v["has_files"] for v in line.json()["versions"]] == [False, False]
    assert records.json() == {"freed_bytes": 0}
    assert all(entry["dataset_id"] != dataset.id for entry in catalog.json()["entries"])


async def test_delete_model_returns_404_without_versions(client, db_session):
    # 준비: 버전이 없는 데이터셋(버전을 모두 지움)
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, False)])
    await client.delete(f"{API}/trained/{dataset.id}")

    # 실행
    response = await client.delete(f"{API}/trained/{dataset.id}/files")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json() == {"detail": "이 데이터셋에는 학습한 버전이 없습니다."}


async def test_delete_version_files_returns_404_when_the_number_is_missing(client, db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, True)])

    # 실행
    response = await client.delete(f"{API}/trained/{dataset.id}/9/files")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


async def test_delete_builtin_returns_409_when_loaded(client, db_session, choose_embedded_models):
    # 준비
    choose_embedded_models(decision_model="d1-2b")

    # 실행
    response = await client.delete(f"{API}/builtin/d1-2b")

    # 확인
    assert response.status_code == status.HTTP_409_CONFLICT


async def test_list_builtin_shows_every_embedded_model(client, db_session):
    # 실행
    response = await client.get(f"{API}/builtin")

    # 확인: 처음부터 줄이 있고, d1-2B의 라이선스 제한이 함께 온다
    assert response.status_code == status.HTTP_200_OK
    rows = {row["key"]: row for row in response.json()}
    assert list(rows) == ["bge-m3", "d1-2b"]
    assert rows["bge-m3"]["state"] == "none"
    assert rows["d1-2b"]["license_tag"] == "LFM 제한"


async def test_download_builtin_returns_202_then_409_while_downloading(client, db_session):
    # 실행
    first = await client.post(f"{API}/builtin/bge-m3/download")
    second = await client.post(f"{API}/builtin/bge-m3/download")
    rows = (await client.get(f"{API}/builtin")).json()

    # 확인
    assert first.status_code == status.HTTP_202_ACCEPTED
    assert first.json()["key"] == "bge-m3"
    assert second.status_code == status.HTTP_409_CONFLICT
    assert rows[0]["state"] == "downloading"


async def test_stop_download_returns_204_then_409(client, db_session):
    # 준비
    await client.post(f"{API}/builtin/bge-m3/download")

    # 실행
    first = await client.delete(f"{API}/builtin/bge-m3/download")
    second = await client.delete(f"{API}/builtin/bge-m3/download")

    # 확인
    assert first.status_code == status.HTTP_204_NO_CONTENT
    assert second.status_code == status.HTTP_409_CONFLICT


async def test_download_builtin_returns_404_for_an_unknown_model(client, db_session):
    # 실행
    response = await client.post(f"{API}/builtin/없음/download")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


async def test_load_builtin_returns_422_before_download(client, db_session):
    # 실행
    response = await client.post(f"{API}/builtin/bge-m3/load", json={"device": "cpu"})

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": "먼저 모델을 받으세요."}


async def test_unload_builtin_returns_204_when_loaded(client, db_session, choose_embedded_models):
    # 준비
    choose_embedded_models(embedding="bge-m3")

    # 실행
    response = await client.delete(f"{API}/builtin/bge-m3/load")
    connections = (await client.get("/api/v1/connections")).json()

    # 확인: 언로드하면 연결 목록에서도 빠진다
    assert response.status_code == status.HTTP_204_NO_CONTENT
    assert connections == []


async def test_unload_builtin_returns_409_when_not_loaded(client, db_session):
    # 실행
    response = await client.delete(f"{API}/builtin/d1-2b/load")

    # 확인
    assert response.status_code == status.HTTP_409_CONFLICT


async def test_delete_builtin_returns_404_for_an_unknown_model(client, db_session):
    # 실행
    response = await client.delete(f"{API}/builtin/없음")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


async def test_delete_tokenizer_returns_404_when_missing(client, db_session):
    # 실행
    response = await client.delete(f"{API}/tokenizers/Qwen--없음")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


async def test_load_list_predict_and_unload_a_version(client, db_session, monkeypatch):
    # 준비: 로드할 수 있는 버전과 가짜 버전 모델 서버
    monkeypatch.setattr(
        devices, "list_devices", lambda: [Device(key="cpu", label="CPU", name="10코어")]
    )
    app.dependency_overrides[models_api.get_http_transport] = lambda: trained_server_transport()
    dataset = await make_loadable_line(db_session)
    url = f"{API}/trained/{dataset.id}/1"

    try:
        # 실행
        found = await client.get(f"{API}/devices")
        loaded = await client.post(f"{url}/load", json={"device": "cpu"})
        listed = await client.get(f"{API}/loaded")
        servers = await client.get(f"{API}/loaded/servers")
        predicted = await client.post(f"{url}/predict", json={"texts": ["환불해 주세요"]})
        blocked = await client.delete(f"{url}/files")
        unloaded = await client.delete(f"{url}/load")
        bad_device = await client.post(f"{url}/load", json={"device": "cuda:7"})
        too_many = await client.post(f"{url}/predict", json={"texts": ["a"] * 65})
    finally:
        app.dependency_overrides.pop(models_api.get_http_transport, None)

    # 확인
    assert [device["key"] for device in found.json()] == ["cpu"]
    assert loaded.status_code == status.HTTP_202_ACCEPTED
    assert (loaded.json()["phase"], loaded.json()["phase_text"]) == ("ok", "로드됨")
    assert [item["number"] for item in listed.json()["items"]] == [1]
    assert servers.json()[0]["max_len"] == 24
    assert predicted.json()["rows"][0]["labels"][0] == {"name": "환불", "logit": 3.2, "prob": 0.95}
    assert blocked.status_code == status.HTTP_409_CONFLICT
    assert unloaded.json() == {"unloaded": True}
    assert bad_device.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert too_many.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)
