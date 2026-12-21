"""원문 읽기에서 조각의 출처와 원문 안 차례가 뒤섞이지 않는지 확인한다."""

from datetime import UTC, datetime

from fastapi import status
from sqlalchemy import select

from dent.modules.retrieval import edits, origins
from dent.modules.retrieval.models import Document
from tests.modules.retrieval.helpers import import_csv

API = "/api/v1/retrieval/documents"


async def test_nested_split_reads_whole_root_and_moves_in_corpus_order(client, db_session):
    text = "\n".join(f"{i}번째 문장은 휴가 규정의 한 줄이다." for i in range(120))
    await import_csv(
        db_session,
        header=["제목", "본문", "부서"],
        rows=[["휴가 규정", text, "인사팀"]],
        mapping={
            "shape": "documents",
            "text": "본문",
            "title": "제목",
            "attribute_columns": ["부서"],
        },
    )
    root_id = await db_session.scalar(select(Document.id))
    chunks = await edits.split_document(db_session, document_id=root_id, max_tokens=240)
    nested = await edits.split_document(db_session, document_id=chunks[1], max_tokens=80)
    await db_session.commit()

    page = (await client.get(f"{API}/{nested[0]}/original")).json()
    assert page["root_id"] == root_id
    assert page["text"] == text
    assert page["attributes"] == {"부서": "인사팀"}
    assert page["passage"] == (await db_session.get(Document, nested[0])).text
    assert page["order"] == 1
    assert page["previous_id"] == chunks[0]
    assert page["next_id"] == nested[1]

    hidden = (await client.get(f"{API}/{root_id}/original")).json()
    assert hidden["text"] == text
    assert hidden["order"] is None and hidden["passage"] is None
    assert hidden["next_id"] == chunks[0]
    assert hidden["parts"] == len(chunks) - 1 + len(nested)


async def test_groups_use_the_actual_row_and_skip_trash_beyond_panel_limit(client, db_session):
    finished = await import_csv(
        db_session,
        header=["본문", "출처"],
        rows=[[f"규정 {i}", "규칙"] for i in range(origins.LAYER_SHOWN + 6)],
        mapping={"shape": "documents", "text": "본문", "group_column": "출처"},
    )
    documents = list(await db_session.scalars(select(Document).order_by(Document.id)))
    documents[-3].trashed_at = datetime.now(UTC)
    await db_session.commit()

    current = documents[-2]
    numbers = await origins.origin_numbers(
        db_session, dataset_id=finished.dataset_id, ids=[current.id, documents[-3].id]
    )
    assert numbers == {current.id: documents[0].id}
    page = (await client.get(f"{API}/{current.id}/original")).json()
    assert page["root_id"] == current.id
    assert page["row_version"] == current.row_version
    assert page["text"] == current.text
    assert page["passage"] is None
    assert page["group_key"] == "규칙"
    assert page["parts"] == len(documents) - 1
    assert page["previous_id"] == documents[-4].id
    assert page["next_id"] == documents[-1].id
    last = (await client.get(f"{API}/{page['next_id']}/original")).json()
    assert last["next_id"] is None
    assert last["previous_id"] == current.id


async def test_original_without_chunks_and_unknown_document(client, db_session):
    await import_csv(
        db_session,
        header=["본문"],
        rows=[["첫줄\n<둘째 줄>"]],
        mapping={"shape": "documents", "text": "본문"},
    )
    document_id = await db_session.scalar(select(Document.id))
    page = (await client.get(f"{API}/{document_id}/original")).json()
    assert page["text"] == "첫줄\n<둘째 줄>"
    assert page["passage"] is None
    assert page["previous_id"] is None and page["next_id"] is None
    missing = await client.get(f"{API}/9999999/original")
    assert missing.status_code == status.HTTP_404_NOT_FOUND
