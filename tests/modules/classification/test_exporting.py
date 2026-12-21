"""분류 내보내기 테스트: 미리 보기(첫 줄 · 파일마다 수 · 출처별 수 · 남은 검사) · 학습 jsonl · 학습 표 · 라벨 목록이
같은 번호를 쓰는지 · 출처 고르기 · 출처 칸 · 묶음 칸(같은 글 · 근접 중복) · 심각이 남아도 막지 않음 · 422 · 404.
분할이 없어 학습에 쓰는 문장(학습 제외 · 휴지통 뺌)을 모두 넣는다."""

import csv
import json

from fastapi import status

from tada.modules.classification import service as classification_service
from tada.modules.classification.jobs import run_export_job
from tada.modules.classification.models import Map, MapStatus, NearDuplicate
from tada.system import exports as exports_service
from tada.system import jobs
from tests.modules.classification.helpers import Row

API = "/api/v1/classification"

ROWS = [
    Row("환불은 언제 되나요", "환불"),
    Row("배송은 얼마나 걸리나요", "배송"),
    Row("주문을 취소하고 싶어요", "환불"),
    Row("택배가 아직 안 왔어요", "배송"),
    Row("결제를 되돌려 주세요", "환불", exclude_reason="manual"),
    Row("휴지통에 넣은 문장입니다", "배송", trashed=True),
    Row("같은 문장인데 라벨이 달라요", "환불"),
    Row("같은 문장인데 라벨이 달라요", "배송"),
]

# 에이전트가 만든 새 문장으로 표시할 줄 (ROWS의 자리)
SYNTHETIC_ROW = 3


async def _make(db_session, make_dataset):
    made = await make_dataset("문의", ROWS)
    made.records[SYNTHETIC_ROW].extra = dict(classification_service.NEW_SENTENCE_EXTRA)
    await db_session.commit()
    return made


async def _run_exports(client, db_session, dataset_id: int, data: dict) -> dict[str, str]:
    """내보내기를 넣고 작업 실행기처럼 돌린다. {파일 모양: 파일 글}."""
    response = await client.post(f"{API}/datasets/{dataset_id}/exports", json=data)
    assert response.status_code == status.HTTP_201_CREATED, response.text
    files = {}
    for item in response.json():
        await run_export_job(await jobs.get_job(db_session, job_id=item["job_id"]))
        export, path = await exports_service.find_file(db_session, export_id=item["id"])
        files[export.format] = path.read_text(encoding="utf-8")
    return files


async def test_preview_export_shows_line_counts_and_left_checks(client, db_session, make_dataset):
    # 준비
    made = await _make(db_session, make_dataset)

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/exports/preview",
        json={"formats": ["train_jsonl", "labels"]},
    )

    # 확인: 학습 제외 · 휴지통은 빠지고, 라벨 충돌(심각)은 막지 않고 보이기만 한다.
    assert response.status_code == status.HTTP_200_OK
    body = response.json()
    assert json.loads(body["line"]) == {
        "text": "환불은 언제 되나요",
        "label": 0,
        "label_text": "환불",
        "split": _split_name(made, made.records[0]),
        "source": "original",
        "label_source": "original",
        "group": made.records[0].id,
    }
    assert [(file["format"], file["records"], file["labels"]) for file in body["files"]] == [
        ("train_jsonl", 6, 2),
        ("labels", 0, 2),
    ]
    assert body["files"][0]["file_name"] == "문의-train.jsonl"
    assert body["source_counts"] == {"original": 5, "synthetic": 1}
    assert (body["excluded"], body["unlabeled"]) == (1, 0)
    conflict = next(check for check in body["checks"] if check["key"] == "conflict")
    assert (conflict["name"], conflict["grade"]) == ("라벨 충돌", "bad")
    assert body["checks"][0]["grade"] == "bad"


async def test_export_writes_jsonl_table_and_labels_with_same_numbers(
    client, db_session, make_dataset
):
    # 준비: 라벨 충돌(심각)이 남아 있다.
    made = await _make(db_session, make_dataset)

    # 실행
    files = await _run_exports(
        client,
        db_session,
        made.dataset.id,
        {"formats": ["train_jsonl", "train_table", "labels"]},
    )

    # 확인: 심각이 남아도 만든다. 세 파일이 같은 라벨 번호를 쓰고, 새 문장은 출처가 synthetic이다.
    lines = [json.loads(line) for line in files["train_jsonl"].splitlines()]
    assert [(line["text"], line["label"], line["source"]) for line in lines] == [
        ("환불은 언제 되나요", 0, "original"),
        ("배송은 얼마나 걸리나요", 1, "original"),
        ("주문을 취소하고 싶어요", 0, "original"),
        ("택배가 아직 안 왔어요", 1, "synthetic"),
        ("같은 문장인데 라벨이 달라요", 0, "original"),
        ("같은 문장인데 라벨이 달라요", 1, "original"),
    ]
    # 같은 문장은 한 묶음(앞 문장 번호), 나머지는 혼자(자기 번호)다.
    same = made.records[6].id
    assert [line["group"] for line in lines] == [
        made.records[0].id,
        made.records[1].id,
        made.records[2].id,
        made.records[3].id,
        same,
        same,
    ]
    table = list(csv.reader(files["train_table"].splitlines()))
    assert table[0] == ["text", "label", "label_text", "split", "source", "label_source", "group"]
    assert table[4] == [
        "택배가 아직 안 왔어요",
        "1",
        "배송",
        _split_name(made, made.records[3]),
        "synthetic",
        "original",
        str(made.records[3].id),
    ]
    assert len(table) == len(lines) + 1
    assert json.loads(files["labels"]) == {
        "id2label": {"0": "환불", "1": "배송"},
        "label2id": {"환불": 0, "배송": 1},
    }


async def test_export_keeps_chosen_sources_without_source_column(client, db_session, make_dataset):
    # 준비
    made = await _make(db_session, make_dataset)

    # 실행: 원본만 · 표에 출처 칸 없이
    files = await _run_exports(
        client,
        db_session,
        made.dataset.id,
        {"formats": ["train_table"], "sources": ["original"], "source_column": False},
    )

    # 확인
    table = list(csv.reader(files["train_table"].splitlines()))
    assert table[0] == ["text", "label", "label_text", "split"]
    assert [row[0] for row in table[1:]] == [
        "환불은 언제 되나요",
        "배송은 얼마나 걸리나요",
        "주문을 취소하고 싶어요",
        "같은 문장인데 라벨이 달라요",
        "같은 문장인데 라벨이 달라요",
    ]


async def test_create_export_returns_422_when_no_records_to_export(
    client, db_session, make_dataset
):
    # 준비: 학습에 쓰는 문장이 모두 원본이다.
    made = await make_dataset("원본만", [Row("환불은 언제 되나요", "환불")])

    # 실행: 에이전트가 만든 새 문장만 고른다.
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/exports",
        json={"formats": ["train_jsonl"], "sources": ["synthetic"]},
    )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {
        "detail": "내보낼 문장이 없습니다. 학습에 쓰는 문장과 넣을 출처를 확인하세요."
    }


async def test_preview_export_returns_404_when_dataset_is_missing(client):
    # 실행
    response = await client.post(
        f"{API}/datasets/999999/exports/preview", json={"formats": ["train_jsonl"]}
    )

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


async def test_export_groups_near_duplicates_of_latest_map(client, db_session, make_dataset):
    # 준비: 다 만든 뜻 분석이 두 문장을 근접 중복으로 찾았다(이어진 쌍: 0-1, 1-2).
    made = await _make(db_session, make_dataset)
    analysis = Map(dataset_id=made.dataset.id, status=MapStatus.DONE)
    db_session.add(analysis)
    await db_session.flush()
    hashes = [made.records[index].text_hash for index in (0, 1, 2)]
    db_session.add_all(
        [
            NearDuplicate(
                map_id=analysis.id, text_hash_a=hashes[0], text_hash_b=hashes[1], similarity=0.95
            ),
            NearDuplicate(
                map_id=analysis.id, text_hash_a=hashes[1], text_hash_b=hashes[2], similarity=0.93
            ),
        ]
    )
    await db_session.commit()

    # 실행
    files = await _run_exports(client, db_session, made.dataset.id, {"formats": ["train_jsonl"]})

    # 확인: 이어진 세 문장이 가장 작은 번호의 묶음이다
    groups = {
        line["text"]: line["group"] for line in map(json.loads, files["train_jsonl"].splitlines())
    }
    first = made.records[0].id
    assert [groups[made.records[index].text] for index in (0, 1, 2)] == [first, first, first]
    assert groups[made.records[3].text] == made.records[3].id


def _split_name(made, record) -> str:
    """테스트 데이터셋의 문장이 든 분할 이름 (conftest: 학습용 'train' · 평가용 'test')."""
    return "test" if record.split_id == made.splits["eval"] else "train"
