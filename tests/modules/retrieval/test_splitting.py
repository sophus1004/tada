"""검색 질의의 분할 테스트: 가져올 때 정하기(원본 분할 이름 그대로 · 같은 묶음 · 규칙) · 옮기기 · 누수 찾기와 맞추기 ·
나누기(정답 문서 · 원문 단위) · AI가 만든 질의(원본이 있으면 평가에 쓰지 않음, 없으면 함께 나눔) · 학습의 자리 · 진단 · 내보내기 묶음."""

from fastapi import status
from sqlalchemy import select

from tada.modules.retrieval import splitting
from tada.modules.retrieval.importing import parse_row
from tada.modules.retrieval.mapping import suggest_mapping
from tada.modules.retrieval.models import Document, Judgment, JudgmentSource, Query, QuerySource
from tada.modules.retrieval.schemas import FieldMappingCreate, ImportCreate
from tada.system.models import Split, TrainingRole
from tada.system.sources import SourceRow
from tada.system.text import make_text_hash
from tests.modules.retrieval.helpers import import_and_run, import_csv
from tests.system.helpers import HF_REPO, huggingface_transport

API = "/api/v1/retrieval"

PAIR_SPLIT_MAPPING = {"shape": "pair", "query": "query", "positive": "doc", "split": "split"}


async def _splits(db_session, dataset_id: int) -> dict[str, str]:
    """질의 글 → 분할 이름."""
    rows = await db_session.execute(
        select(Query.text, Split.name)
        .outerjoin(Split, Split.id == Query.split_id)
        .where(Query.dataset_id == dataset_id)
    )
    return dict(rows.tuples().all())


async def _split_ids(client, dataset_id: int) -> dict[str, int]:
    """분할 이름 → 번호 (분할 탭 API)."""
    body = (await client.get(f"{API}/datasets/{dataset_id}/splits")).json()
    return {split["name"]: split["id"] for split in body["splits"]}


async def _ids(db_session, dataset_id: int) -> dict[str, int]:
    """질의 글 → 번호."""
    rows = await db_session.execute(
        select(Query.text, Query.id).where(Query.dataset_id == dataset_id)
    )
    return dict(rows.tuples().all())


async def _add_synthetic(db_session, *, dataset_id: int, text: str, document_id: int) -> int:
    """청크 하나로 만든 질의(AI가 만든 질의)와 그 정답 판정을 넣는다. 질의 번호."""
    query = Query(
        dataset_id=dataset_id,
        text=text,
        text_hash=make_text_hash(text),
        source=QuerySource.SYNTHETIC.value,
        source_document_id=document_id,
    )
    db_session.add(query)
    await db_session.flush()
    db_session.add(
        Judgment(
            query_id=query.id,
            document_id=document_id,
            dataset_id=dataset_id,
            grade=1,
            source=JudgmentSource.SYNTHETIC.value,
        )
    )
    await db_session.flush()
    return query.id


# ---------- 가져올 때 정하기 ----------


async def test_import_reads_the_split_column_and_places_unknown_values_with_their_group(
    db_session,
):
    # 준비: 정답 문서가 같은 질의는 한 묶음. 분할 값이 없는 질의는 같은 묶음에 먼저 든 질의의 쪽을 따른다.
    rows = [
        ["환불 기간", "환불은 3일 걸립니다.", "train"],
        ["환불 며칠", "환불은 3일 걸립니다.", ""],
        ["배송 기간", "배송은 이틀 걸립니다.", "test"],
        ["배송 며칠", "배송은 이틀 걸립니다.", "모르는 값"],
    ]

    # 실행
    finished = await import_csv(
        db_session, header=["query", "doc", "split"], rows=rows, mapping=PAIR_SPLIT_MAPPING
    )

    # 확인: 원본 이름 그대로, 값 없는 질의는 같은 묶음을 따른다
    assert await _splits(db_session, finished.dataset_id) == {
        "환불 기간": "train",
        "환불 며칠": "train",
        "배송 기간": "test",
        "배송 며칠": "모르는 값",
    }
    summary = await splitting.summary(db_session, dataset_id=finished.dataset_id)
    assert {split.name for split in summary.splits} == {"train", "test", "모르는 값"}
    # 분할은 이름뿐이라 같은 정답 문서의 질의가 test · 모르는 값에 나뉘면 누수다
    assert summary.leak_groups == 1


async def test_import_huggingface_uses_the_split_names(db_session):
    # 준비: train 둘 · validation 하나(질의 = 글, 정답 문서 = 라벨 이름)
    data = ImportCreate(
        new_dataset_name="허깅페이스 검색",
        source="huggingface",
        repo=HF_REPO,
        config="default",
        mapping=FieldMappingCreate(shape="pair", query="text", positive="label"),
    )

    # 실행
    finished = await import_and_run(db_session, data, transport=huggingface_transport())

    # 확인: 이름 그대로. '좋아요'와 '최고예요'는 정답 문서('긍정')가 같아 한 묶음인데 원본 분할이 달라 누수다.
    found = await _splits(db_session, finished.dataset_id)
    assert found == {"좋아요": "train", "별로예요": "train", "최고예요": "validation"}
    summary = await splitting.summary(db_session, dataset_id=finished.dataset_id)
    assert (summary.leak_groups, summary.leak_items, summary.grade) == (1, 2, "warn")


def test_parse_row_reads_the_split_from_the_column_or_the_split_name():
    # 준비
    mapping = FieldMappingCreate(shape="pair", query="q", positive="d", split="s")
    plain = FieldMappingCreate(shape="pair", query="q", positive="d")

    # 실행
    from_column = parse_row(
        SourceRow(line=1, values={"q": "가", "d": "나", "s": "dev"}, split_name=None),
        mapping=mapping,
    )
    from_name = parse_row(
        SourceRow(line=2, values={"q": "가", "d": "나"}, split_name="train"), mapping=plain
    )
    unknown = parse_row(
        SourceRow(line=3, values={"q": "가", "d": "나", "s": "?"}, split_name=None), mapping=mapping
    )

    # 확인: 원본 값을 그대로 남긴다(용도는 가져오기가 짐작한다)
    assert from_column.split_value == "dev"
    assert from_name.split_value == "train"
    assert unknown.split_value == "?"
    assert "s" not in from_column.extra


def test_suggest_mapping_picks_the_split_column_only_for_query_shapes():
    # 실행
    pair = suggest_mapping(["query", "positive", "split"])
    documents = suggest_mapping(["text", "split"])

    # 확인
    assert pair.split == "split"
    assert documents.split is None


# ---------- 옮기기 · 누수 · 다시 나누기 ----------


async def test_moving_a_query_moves_its_group_and_keeps_synthetic_queries_in_train(
    client, db_session
):
    # 준비: 원본 질의 둘(정답 같음)과 그 정답 청크로 만든 질의 하나
    finished = await import_csv(
        db_session,
        header=["query", "doc", "split"],
        rows=[["환불 기간", "환불은 3일", "train"], ["환불 며칠", "환불은 3일", "train"]],
        mapping=PAIR_SPLIT_MAPPING,
    )
    document_id = await db_session.scalar(select(Document.id).where(Document.text == "환불은 3일"))
    await _add_synthetic(
        db_session, dataset_id=finished.dataset_id, text="환불 걸리는 날", document_id=document_id
    )
    await db_session.commit()
    ids = await _ids(db_session, finished.dataset_id)
    test_split = (
        await client.post(f"{API}/datasets/{finished.dataset_id}/splits", json={"name": "test"})
    ).json()["id"]
    await splitting.place_new(
        db_session, dataset_id=finished.dataset_id, query_ids=[ids["환불 걸리는 날"]]
    )
    await db_session.commit()

    # 실행
    response = await client.post(
        f"{API}/datasets/{finished.dataset_id}/queries/bulk",
        json={"query_ids": [ids["환불 기간"]], "action": "move_split", "split_id": test_split},
    )

    # 확인: 묶음째 test로 옮기고, 학습할 때 평가 자리의 AI가 만든 질의는 평가에 쓰지 않는다
    assert response.json() == {"changed": 3}
    assert await _splits(db_session, finished.dataset_id) == {
        "환불 기간": "test",
        "환불 며칠": "test",
        "환불 걸리는 날": "test",
    }
    picked = await splitting.training_split(db_session, dataset_id=finished.dataset_id)
    assert (picked.train, picked.dropped) == ([], [ids["환불 걸리는 날"]])
    assert sorted(picked.eval) == sorted([ids["환불 기간"], ids["환불 며칠"]])
    assert await splitting.synthetic_count(db_session, dataset_id=finished.dataset_id) == 1


async def test_synthetic_answers_do_not_cross_validation(db_session):
    finished = await import_csv(
        db_session,
        header=["query", "doc", "split"],
        rows=[["환불 기간", "환불은 3일", "validation"], ["문의", "상담은 매일", "train"]],
        mapping=PAIR_SPLIT_MAPPING,
    )
    did = finished.dataset_id
    query = await db_session.scalar(select(Query).where(Query.text == "환불 기간"))
    other = await db_session.scalar(select(Query).where(Query.text == "문의"))
    doc = await db_session.scalar(select(Document.id).where(Document.text == "환불은 3일"))
    made = await _add_synthetic(db_session, dataset_id=did, text="환불 며칠", document_id=doc)
    generated = await db_session.get(Query, made)
    generated.split_id = other.split_id
    await db_session.flush()
    roles = {query.split_id: TrainingRole.DEV, other.split_id: TrainingRole.TRAIN}
    assert len(await splitting.leaks(db_session, dataset_id=did)) == 1
    assert await splitting.leaks(db_session, dataset_id=did, roles=roles) == []
    picked = await splitting.training_split(db_session, dataset_id=did, roles=roles)
    assert (picked.train, picked.dev, picked.dropped) == ([other.id], [query.id], [made])
    query.source = QuerySource.SYNTHETIC.value
    await db_session.flush()
    mixed = await splitting.training_split(db_session, dataset_id=did, roles=roles)
    assert (mixed.train, mixed.dev, mixed.dropped) == ([other.id], [query.id], [made])


async def test_patch_query_split_moves_the_group(client, db_session):
    # 준비
    finished = await import_csv(
        db_session,
        header=["query", "doc", "split"],
        rows=[["환불 기간", "환불은 3일", "test"], ["환불 며칠", "환불은 3일", "test"]],
        mapping=PAIR_SPLIT_MAPPING,
    )
    query = await db_session.scalar(select(Query).where(Query.text == "환불 기간"))
    train_split = (
        await client.post(
            f"{API}/datasets/{finished.dataset_id}/splits",
            json={"name": "train"},
        )
    ).json()["id"]

    # 실행
    response = await client.patch(
        f"{API}/queries/{query.id}",
        json={"split_id": train_split, "row_version": query.row_version},
    )

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["query"]["split_name"] == "train"
    assert await _splits(db_session, finished.dataset_id) == {
        "환불 기간": "train",
        "환불 며칠": "train",
    }


async def test_leaks_show_in_diagnosis_and_queries_and_are_fixed_to_the_majority(
    client, db_session
):
    # 준비: 정답이 같은 질의 셋이 학습 둘 · 평가 하나로 걸쳤다
    finished = await import_csv(
        db_session,
        header=["query", "doc", "split"],
        rows=[
            ["환불 기간", "환불은 3일", "train"],
            ["환불 며칠", "환불은 3일", "train"],
            ["환불 언제", "환불은 3일", "test"],
            ["배송 기간", "배송은 이틀", "test"],
        ],
        mapping=PAIR_SPLIT_MAPPING,
    )
    dataset_id = finished.dataset_id

    # 실행
    overview = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()
    leaked = (await client.get(f"{API}/datasets/{dataset_id}/queries?problem=split_leak")).json()
    preview = await client.get(f"{API}/datasets/{dataset_id}/splits/fix-leaks/preview")
    assert preview.status_code == 200
    assert preview.json()["moved"] == 2
    assert preview.json()["leaks_after"] == 0
    assert {c["name"]: c["after"] for c in preview.json()["columns"]} == {"train": 0, "test": 4}
    assert (await client.get(f"{API}/datasets/{dataset_id}/splits")).json()["leak_groups"] == 1
    fixed = await client.post(f"{API}/datasets/{dataset_id}/splits/fix-leaks")
    test_split = (await _split_ids(client, dataset_id))["test"]
    evaluation = (
        await client.get(f"{API}/datasets/{dataset_id}/queries", params={"split": str(test_split)})
    ).json()

    # 확인
    check = next(check for check in overview["checks"] if check["key"] == "split_leak")
    assert (check["grade"], check["value"], check["view_problem"]) == ("warn", "3", "split_leak")
    assert overview["split"]["leak_groups"] == 1
    assert sorted(item["text"] for item in leaked["items"]) == [
        "환불 기간",
        "환불 며칠",
        "환불 언제",
    ]
    assert fixed.status_code == status.HTTP_200_OK
    counts = {split["name"]: split["count"] for split in fixed.json()["splits"]}
    assert (fixed.json()["leak_groups"], counts) == (0, {"train": 3, "test": 1})
    assert [item["text"] for item in evaluation["items"]] == ["배송 기간"]


async def test_splitting_by_answer_document_keeps_queries_of_one_document_together(
    client, db_session
):
    # 준비: 문서 열 개, 문서마다 질의 셋(모두 test)
    finished = await import_csv(
        db_session,
        header=["query", "doc", "split"],
        rows=[
            [f"질의 {doc}-{index}", f"문서 {doc} 본문", "test"]
            for doc in range(10)
            for index in range(3)
        ],
        mapping=PAIR_SPLIT_MAPPING,
    )
    dataset_id = finished.dataset_id
    test_split = (await _split_ids(client, dataset_id))["test"]
    request = {
        "target": "all",
        "outputs": [
            {"name": "train", "share": 70},
            {"split_id": test_split},
        ],
        "unit": "answer",
        "method": "random",
        "seed": 1,
    }

    # 실행
    preview = await client.post(f"{API}/datasets/{dataset_id}/splits/preview", json=request)
    applied = await client.post(f"{API}/datasets/{dataset_id}/splits/apply", json=request)
    label_rejected = await client.post(
        f"{API}/datasets/{dataset_id}/splits/preview", json={**request, "method": "label_share"}
    )

    # 확인: 정답 문서 단위라 누수가 없고, 질의 단위면 누수가 생길 수 있음을 알린다 · 라벨 나누기는 없다
    body = preview.json()
    assert body["leaks_after"] == 0
    assert set(body["unit_leaks"]) == {"query", "group", "answer", "origin"}
    assert body["units"] == 10
    counts = {split["name"]: split["count"] for split in applied.json()["splits"]}
    assert counts["train"] + counts["test"] == 30
    assert counts["train"] % 3 == 0
    assert label_rejected.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_get_splits_returns_404_for_a_missing_dataset(client):
    # 실행
    response = await client.get(f"{API}/datasets/999999/splits")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


# ---------- AI가 만든 질의: 원본이 없으면 함께 나눔 ----------


async def test_documents_only_dataset_splits_synthetic_queries_until_originals_arrive(db_session):
    # 준비: 문서만 데이터셋의 청크마다 AI가 만든 질의
    finished = await import_csv(
        db_session,
        header=["text"],
        rows=[[f"문서 {index}번 본문입니다."] for index in range(40)],
        mapping={"shape": "documents", "text": "text"},
    )
    dataset_id = finished.dataset_id
    documents = list(
        await db_session.scalars(
            select(Document.id).where(Document.dataset_id == dataset_id).order_by(Document.id)
        )
    )
    made = [
        await _add_synthetic(
            db_session, dataset_id=dataset_id, text=f"질의 {index}", document_id=document_id
        )
        for index, document_id in enumerate(documents)
    ]

    # 실행
    await splitting.place_new(db_session, dataset_id=dataset_id, query_ids=made)
    await db_session.commit()
    before = await splitting.training_split(db_session, dataset_id=dataset_id)
    await import_csv(
        db_session,
        header=["query", "doc"],
        rows=[["원본 질의", "문서 0번 본문입니다."]],
        mapping={"shape": "pair", "query": "query", "positive": "doc"},
        dataset_id=dataset_id,
    )
    after = await splitting.training_split(db_session, dataset_id=dataset_id)

    # 확인: 원본이 없을 때는 AI가 만든 질의도 규칙대로 test에 들어 평가에 쓰고(합성 평가),
    # 원본이 들어오면 test의 AI가 만든 질의로는 평가하지 않는다
    assert before.eval
    assert not set(after.eval) & set(made)
    assert set(before.eval) <= set(after.dropped)


# ---------- 내보내기 묶음과 같은 잇기 ----------


async def test_link_queries_joins_queries_by_positive_origin_and_same_text(db_session):
    # 준비
    finished = await import_csv(
        db_session,
        header=["query", "doc"],
        rows=[["가", "문서 하나"], ["나", "문서 하나"], ["다", "문서 둘"]],
        mapping={"shape": "pair", "query": "query", "positive": "doc"},
    )
    loaded = await splitting.query_groups(db_session, dataset_id=finished.dataset_id)

    # 실행
    sizes = sorted(len(members) for members in loaded.groups)

    # 확인
    assert sizes == [1, 2]
    assert loaded.has_originals
