"""검색 평가 데이터 테스트: 미리 보기(칸 · 정답 종류 짐작) · 넣기(같은 질의 합치기 · 올린 파일 지움 · 422) ·
재기(문서 번호 · 답 글 · 같은 글 · 코퍼스에 없는 정답 · 모두 찾음) · 결과 거르기 · 자세히 · API(202 · 409 · 404 · 204).

버전은 검색 학습 테스트의 가짜 학습 프로세스로 만들고 로드해 둔다. 모델 서버는 질의 글마다 정한 위 문서를 내는 가짜다.
"""

import json
from datetime import UTC, datetime

import httpx
from fastapi import status
from sqlalchemy import select

from tada.modules.retrieval import evaluating, training
from tada.modules.retrieval.jobs import run_eval_job
from tada.modules.retrieval.models import (
    Document,
    EvalAnswerBy,
    EvalQuery,
    EvalRunStatus,
    Judgment,
    Query,
)
from tada.system import serving
from tada.system.config import get_settings
from tada.system.models import Dataset, Job
from tests.modules.retrieval.test_training import (
    make_corpus,
    ready_to_train,  # noqa: F401  (가짜 학습 · 장치 픽스처)
    run_job,
)
from tests.system.helpers import upload, upload_state

API = "/api/v1/retrieval"


async def _positive(db_session, text: str) -> Document:
    """질의 글의 정답 문서."""
    return await db_session.scalar(
        select(Document)
        .join(Judgment, Judgment.document_id == Document.id)
        .join(Query, Query.id == Judgment.query_id)
        .where(Query.text == text, Judgment.grade == 1)
    )


async def _loaded_version(db_session) -> Dataset:
    """검색 버전 #1을 학습하고 로드해 둔 데이터셋."""
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, run.id)
    await serving.load(
        db_session,
        settings=get_settings(),
        dataset_id=dataset.id,
        number=1,
        device="cpu",
        training_active=False,
    )
    return dataset


def _server(hits_by_text: dict[str, list[int]]) -> httpx.MockTransport:
    """가짜 검색 버전 모델 서버: 질의 글마다 정한 위 문서(점수는 위에서부터 줄어듦)."""

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"app": "dent-model", "status": "ok"})
        body = json.loads(request.content)
        rows = [
            {
                "tokens": 5,
                "cut": 0,
                "hits": [[doc, round(0.9 - n * 0.01, 4)] for n, doc in enumerate(hits_by_text[t])],
            }
            for t in body["texts"]
        ]
        return httpx.Response(200, json={"rows": rows, "ms": 3.0, "max_len": 64, "documents": 54})

    return httpx.MockTransport(reply)


async def _run(db_session, *, dataset_id: int, eval_set_id: int, transport) -> int:
    """버전 #1로 재는 작업을 넣고 가짜 모델 서버로 끝까지 돈다. 잰 번호를 돌려준다."""
    run = await evaluating.start_eval_run(
        db_session, dataset_id=dataset_id, eval_set_id=eval_set_id, number=1
    )
    job = await db_session.scalar(
        select(Job).where(
            Job.kind == evaluating.EVAL_RUN_JOB_KIND, Job.params["run_id"].as_integer() == run.id
        )
    )
    await run_eval_job(job, transport=transport)
    db_session.expunge_all()
    return run.id


# ---------- 미리 보기 · 넣기 ----------


async def test_preview_guesses_columns_and_suggests_document_numbers(db_session):
    # 준비: 질의 칸 question · 정답 칸 doc_id(TADA 문서 번호)
    dataset = await make_corpus(db_session)
    first = await _positive(db_session, "학습 질의 0")
    second = await _positive(db_session, "학습 질의 1")
    content = f"question,doc_id\n새 질의 하나,{first.id}\n새 질의 둘,{second.id}\n,{first.id}\n"
    preview = await upload(db_session, "평가.csv", content.encode())

    # 실행
    result = await evaluating.preview_file(
        db_session,
        dataset_id=dataset.id,
        upload_id=preview.upload_id,
        sheet=None,
        query_column=None,
        answer_column=None,
    )

    # 확인: 칸을 짐작하고, 질의가 빈 줄은 건너뛰고, 문서 번호가 둘 다 맞아 문서 번호를 권한다
    assert (result.parsed.query_column, result.parsed.answer_column) == ("question", "doc_id")
    assert (result.parsed.rows, result.parsed.skipped, len(result.parsed.queries)) == (3, 1, 2)
    by_kind = {kind.answer_by: kind for kind in result.kinds}
    assert by_kind[EvalAnswerBy.DOCUMENT].matched == 2
    assert result.suggested == EvalAnswerBy.DOCUMENT


async def test_create_eval_set_merges_rows_of_the_same_query_and_discards_the_upload(db_session):
    # 준비: 같은 질의가 두 줄(정답 둘), 정답 칸에 번호 둘을 쉼표로 적은 줄
    dataset = await make_corpus(db_session)
    content = '질의,정답\n질의 하나,1\n질의 하나,2\n질의 둘,"3, 4"\n'
    preview = await upload(db_session, "평가.csv", content.encode())

    # 실행
    eval_set = await evaluating.create_eval_set(
        db_session,
        dataset_id=dataset.id,
        upload_id=preview.upload_id,
        sheet=None,
        query_column="질의",
        answer_column="정답",
        answer_by=EvalAnswerBy.DOCUMENT,
    )

    # 확인: 질의 둘 · 정답 넷, 올린 파일은 지웠다
    queries = list(
        await db_session.scalars(
            select(EvalQuery)
            .where(EvalQuery.eval_set_id == eval_set.id)
            .order_by(EvalQuery.position)
        )
    )
    assert [(query.text, query.answers) for query in queries] == [
        ("질의 하나", ["1", "2"]),
        ("질의 둘", ["3", "4"]),
    ]
    assert (eval_set.query_count, eval_set.answer_count, eval_set.name) == (2, 4, "평가.csv")
    assert await upload_state(db_session, preview.upload_id) == (False, True)


async def test_create_eval_set_returns_422_without_queries_or_with_a_missing_column(
    client, db_session
):
    # 준비
    dataset = await make_corpus(db_session)
    empty = await upload(db_session, "빈.csv", "질의,정답\n,1\n".encode())
    other = await upload(db_session, "다른.csv", "질의,정답\n질의,1\n".encode())

    # 실행
    no_rows = await client.post(
        f"{API}/datasets/{dataset.id}/eval-sets",
        json={
            "upload_id": empty.upload_id,
            "query_column": "질의",
            "answer_column": "정답",
            "answer_by": "document",
        },
    )
    no_column = await client.post(
        f"{API}/datasets/{dataset.id}/eval-sets",
        json={
            "upload_id": other.upload_id,
            "query_column": "질문",
            "answer_column": "정답",
            "answer_by": "document",
        },
    )

    # 확인
    assert no_rows.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert no_rows.json() == {"detail": evaluating.NO_QUERIES_MESSAGE}
    assert no_column.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert no_column.json() == {"detail": "'질문' 칸이 파일에 없습니다."}


# ---------- 재기 ----------


async def test_eval_run_scores_document_answers_with_copies_and_missing_answers(db_session):
    # 준비: 버전을 로드하고, 정답이 1위 · 3위 · 위 100 밖 · 같은 글 복사본만 1위 · 코퍼스에 없음인 질의 다섯
    dataset = await _loaded_version(db_session)
    a = await _positive(db_session, "학습 질의 0")
    b = await _positive(db_session, "학습 질의 1")
    c = await _positive(db_session, "학습 질의 2")
    d = await _positive(db_session, "학습 질의 3")
    gone = await _positive(db_session, "학습 질의 4")
    copy = Document(
        dataset_id=dataset.id, text=d.text, text_hash=d.text_hash, input_hash=d.input_hash
    )
    db_session.add(copy)
    gone.trashed_at = datetime.now(UTC)
    await db_session.commit()
    others = [
        doc.id for doc in await db_session.scalars(select(Document).order_by(Document.id).limit(12))
    ]
    others = [doc for doc in others if doc not in {a.id, b.id, c.id, d.id, copy.id, gone.id}]
    rows = [("1위", a.id), ("3위", b.id), ("놓침", c.id), ("복사본", d.id), ("없음", gone.id)]
    content = "query,answer\n" + "".join(f"{text},{doc}\n" for text, doc in rows)
    preview = await upload(db_session, "평가.csv", content.encode())
    eval_set = await evaluating.create_eval_set(
        db_session,
        dataset_id=dataset.id,
        upload_id=preview.upload_id,
        sheet=None,
        query_column="query",
        answer_column="answer",
        answer_by=EvalAnswerBy.DOCUMENT,
    )
    transport = _server(
        {
            "1위": [a.id, *others],
            "3위": [others[0], others[1], b.id],
            "놓침": others,
            "복사본": [copy.id, *others],
            "없음": others,
        }
    )

    # 실행
    run_id = await _run(
        db_session, dataset_id=dataset.id, eval_set_id=eval_set.id, transport=transport
    )

    # 확인: 잰 질의 넷(코퍼스에 없는 정답 하나는 뺌), 복사본도 정답, 1위 둘 · 3위 하나 · 놓침 하나
    run, number = await evaluating.get_eval_run(db_session, dataset_id=dataset.id, run_id=run_id)
    metrics = run.metrics
    assert run.status == EvalRunStatus.DONE and number == 1
    assert (metrics["queries"], metrics["evaluated"], metrics["unscored"]) == (5, 4, 1)
    assert metrics["missing_answers"] == 1
    assert metrics["first"] == 2
    assert metrics["recall_at_10"] == 0.75
    assert metrics["all_found_at_10"] == 0.75
    assert metrics["mrr_at_10"] == round((1 + 1 / 3 + 0 + 1) / 4, 4)
    assert [item["name"] for item in metrics["board"]][-1] == "모두 찾음@10"
    page, total, counts = await evaluating.list_results(
        db_session, dataset_id=dataset.id, run_id=run_id, result="all", limit=50, offset=0
    )
    assert total == 5 and counts == {"all": 5, "not_first": 2, "miss": 1, "missing": 1}
    assert page[0].text == "놓침"
    detail = await evaluating.result_detail(
        db_session,
        dataset_id=dataset.id,
        run_id=run_id,
        eval_query_id=next(row.result.eval_query_id for row in page if row.text == "복사본"),
    )
    assert detail.hits[0].document_id == copy.id and detail.hits[0].answers == [0]


async def test_eval_run_finds_answer_text_inside_documents(db_session):
    # 준비: 정답 칸이 문서 글의 한 부분(답 글)
    dataset = await _loaded_version(db_session)
    a = await _positive(db_session, "학습 질의 5")
    others = [
        doc.id
        for doc in await db_session.scalars(
            select(Document).where(Document.id != a.id).order_by(Document.id).limit(5)
        )
    ]
    content = "질문,답\n답 글 질의,학습 질의 5의 정답\n없는 답 질의,어디에도 없는 글\n"
    preview = await upload(db_session, "답글.csv", content.encode())
    eval_set = await evaluating.create_eval_set(
        db_session,
        dataset_id=dataset.id,
        upload_id=preview.upload_id,
        sheet=None,
        query_column="질문",
        answer_column="답",
        answer_by=EvalAnswerBy.TEXT,
    )
    transport = _server({"답 글 질의": [*others[:1], a.id], "없는 답 질의": others})

    # 실행
    run_id = await _run(
        db_session, dataset_id=dataset.id, eval_set_id=eval_set.id, transport=transport
    )

    # 확인: 답 글이 든 문서를 2위에서 찾았고, 코퍼스 어디에도 없는 답 글은 점수에서 뺀다
    run, _number = await evaluating.get_eval_run(db_session, dataset_id=dataset.id, run_id=run_id)
    assert (run.metrics["evaluated"], run.metrics["missing_answers"]) == (1, 1)
    assert run.metrics["mrr_at_10"] == 0.5
    assert run.metrics["rank_buckets"]["2-3"] == 1


# ---------- API ----------


async def test_eval_api_starts_reads_and_deletes_with_409_and_404(client, db_session):
    # 준비: 버전은 학습했지만 로드하지 않았다
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, run.id)
    other = Dataset(module="retrieval", name="다른 데이터셋")
    db_session.add(other)
    await db_session.commit()
    preview = await upload(db_session, "평가.csv", "질의,정답\n질의 하나,1\n".encode())
    created = await client.post(
        f"{API}/datasets/{dataset.id}/eval-sets",
        json={
            "upload_id": preview.upload_id,
            "query_column": "질의",
            "answer_column": "정답",
            "answer_by": "document",
        },
    )
    set_id = created.json()["id"]

    # 실행
    not_loaded = await client.post(
        f"{API}/datasets/{dataset.id}/eval-sets/{set_id}/runs", json={"number": 1}
    )
    listed = await client.get(f"{API}/datasets/{dataset.id}/eval-sets")
    elsewhere = await client.post(
        f"{API}/datasets/{other.id}/eval-sets/{set_id}/runs", json={"number": 1}
    )
    deleted = await client.delete(f"{API}/datasets/{dataset.id}/eval-sets/{set_id}")
    after = await client.get(f"{API}/datasets/{dataset.id}/eval-sets")

    # 확인
    assert created.status_code == status.HTTP_201_CREATED
    assert not_loaded.status_code == status.HTTP_409_CONFLICT
    assert not_loaded.json() == {"detail": serving.NOT_LOADED_MESSAGE}
    assert [item["name"] for item in listed.json()] == ["평가.csv"]
    assert elsewhere.status_code == status.HTTP_404_NOT_FOUND
    assert deleted.status_code == status.HTTP_204_NO_CONTENT
    assert after.json() == []


async def test_eval_run_fails_with_the_reason_when_the_server_is_not_ready(db_session):
    # 준비: 로드했지만 모델 서버가 아직 불러오는 중
    dataset = await _loaded_version(db_session)
    preview = await upload(db_session, "평가.csv", "질의,정답\n질의 하나,1\n".encode())
    eval_set = await evaluating.create_eval_set(
        db_session,
        dataset_id=dataset.id,
        upload_id=preview.upload_id,
        sheet=None,
        query_column="질의",
        answer_column="정답",
        answer_by=EvalAnswerBy.DOCUMENT,
    )
    loading = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"app": "dent-model", "status": "loading"})
    )

    # 실행
    run_id = await _run(
        db_session, dataset_id=dataset.id, eval_set_id=eval_set.id, transport=loading
    )

    # 확인: 잰 기록과 작업이 같은 까닭으로 실패
    run, _number = await evaluating.get_eval_run(db_session, dataset_id=dataset.id, run_id=run_id)
    job = await db_session.scalar(
        select(Job).where(
            Job.kind == evaluating.EVAL_RUN_JOB_KIND, Job.params["run_id"].as_integer() == run_id
        )
    )
    assert run.status == EvalRunStatus.FAILED
    assert run.error is not None and run.error.startswith("버전이 아직 준비되지 않았습니다")
    assert job.error == run.error
