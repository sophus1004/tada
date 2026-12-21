"""평가 가져오기 테스트: 실행 기록을 과제 · 실행 · 판정으로 넣고(같은 번호 묶기 · 평가자마다 판정 · 채점기 점수 ·
실패 유형 읽기), 학습 데이터 글을 넣고, 읽을 수 없는 줄은 건너뛰고, 다시 돌려도 같다."""

from fastapi import status
from sqlalchemy import func, select

from tada.modules.evaluation import importing
from tada.modules.evaluation.models import Reference, Run, Task, Verdict
from tada.modules.evaluation.schemas import FieldMappingCreate
from tada.system.sources import SourceRow
from tests.modules.evaluation.helpers import (
    API,
    broken_run,
    import_references,
    import_rows,
    lookup_run,
    row,
)


async def test_import_groups_runs_by_task_and_run_keys(db_session):
    # 준비: 과제 T1의 실행 둘(R1은 두 평가자가 봄) · 과제 T2의 실행 하나(판정 없음)
    first = lookup_run("D1 주문 상태 알려 주세요", "D1", "배송 중", "D1은 배송 중입니다.")
    rows = [
        row("T1", "R1", first, outcome="성공", rater="가", judge_score=0.9),
        row("T1", "R1", first, outcome="fail", failed_step=4, failure="결과 읽기", rater="나"),
        row("T1", "R2", first, outcome="0", failed_step=2, failure="wrong_args", rater="가"),
        row("T2", "R3", lookup_run("D2 주문은요?", "D2", "배송 완료", "D2는 배송 완료입니다.")),
    ]

    # 실행
    finished = await import_rows(db_session, rows)

    # 확인
    assert finished.status == "done"
    assert finished.rows_added == 4
    tasks = (await db_session.scalars(select(Task).order_by(Task.id))).all()
    assert [task.task_key for task in tasks] == ["T1", "T2"]
    assert tasks[0].text == "D1 주문 상태 알려 주세요"
    runs = (await db_session.scalars(select(Run).order_by(Run.id))).all()
    assert [run.run_key for run in runs] == ["R1", "R2", "R3"]
    assert runs[0].answer_length == len("D1은 배송 중입니다.")
    verdicts = (await db_session.scalars(select(Verdict).order_by(Verdict.id))).all()
    summary = [(v.judge, v.rater, v.choice, v.step, v.failure) for v in verdicts]
    assert summary == [
        ("human", "가", "success", None, None),
        ("import", None, "success", None, None),
        ("human", "나", "fail", 3, "read_result"),
        ("human", "가", "fail", 1, "args_grounded"),
    ]


async def test_import_marks_broken_tool_calls(db_session):
    # 실행
    await import_rows(db_session, [row("T1", "R1", broken_run("D1 상태?"))])

    # 확인
    run = await db_session.scalar(select(Run))
    assert [mark["turn"] for mark in run.marks["tool_format"]] == [1]


async def test_import_skips_rows_without_messages(db_session):
    # 준비
    rows = [row("T1", "R1", []), {**row("T2", "R2", []), "messages": "목록 아님"}]

    # 실행
    finished = await import_rows(db_session, rows)

    # 확인
    reasons = [line["reason"] for line in finished.skipped_lines]
    assert reasons == ["빈 실행", "대화 목록이 아님"]
    assert await db_session.scalar(select(func.count()).select_from(Run)) == 0


async def test_adding_another_raters_file_attaches_verdicts_to_existing_runs(db_session):
    # 준비
    messages = lookup_run("D1 상태?", "D1", "배송 중", "배송 중입니다.")
    first = await import_rows(db_session, [row("T1", "R1", messages, outcome="성공", rater="가")])

    # 실행: 같은 실행 번호에 다른 평가자의 판정만 더한다
    await import_rows(
        db_session,
        [row("T1", "R1", messages, outcome="성공", rater="나")],
        dataset_id=first.dataset_id,
    )

    # 확인
    assert await db_session.scalar(select(func.count()).select_from(Run)) == 1
    raters = (await db_session.scalars(select(Verdict.rater).order_by(Verdict.id))).all()
    assert raters == ["가", "나"]


async def test_reference_import_stores_texts_and_skips_empty(db_session):
    # 준비
    created = await import_rows(db_session, [row("T1", "R1", broken_run("D1?"))])

    # 실행
    imported = await import_references(
        db_session, dataset_id=created.dataset_id, texts=["첫 학습 지시", "", "둘째 학습 지시"]
    )

    # 확인
    texts = (await db_session.scalars(select(Reference.text).order_by(Reference.id))).all()
    assert texts == ["첫 학습 지시", "둘째 학습 지시"]
    assert [line["reason"] for line in imported.skipped_lines] == ["빈 글"]


def test_parse_run_reads_outcome_words_and_failure_names():
    # 준비
    mapping = FieldMappingCreate(
        kind="runs", messages="m", outcome="o", failed_step="s", failure="f", judge_score="j"
    )
    messages = lookup_run("질문", "D1", "배송 중", "답")

    # 실행
    parsed = importing.parse_run(
        SourceRow(
            line=1,
            values={"m": messages, "o": "실패", "s": "4", "f": "답 근거", "j": "75"},
            split_name=None,
        ),
        mapping=mapping,
    )

    # 확인
    assert not isinstance(parsed, str)
    assert (parsed.outcome, parsed.step, parsed.failure) == ("fail", 3, "answer_grounded")
    assert parsed.judge_score == 0.75


async def test_mapping_suggest_picks_runs_or_reference(client):
    # 실행
    runs = await client.post(
        f"{API}/mapping/suggest",
        json={"columns": ["task_id", "run_id", "messages", "tools", "outcome", "rater", "score"]},
    )
    reference = await client.post(f"{API}/mapping/suggest", json={"columns": ["prompt"]})

    # 확인
    assert runs.status_code == status.HTTP_200_OK
    found = runs.json()
    assert (found["kind"], found["messages"], found["task_key"], found["run_key"]) == (
        "runs",
        "messages",
        "task_id",
        "run_id",
    )
    assert (found["outcome"], found["rater"], found["judge_score"]) == ("outcome", "rater", "score")
    assert reference.json()["kind"] == "reference"
    assert reference.json()["text"] == "prompt"


async def test_import_with_missing_column_fails_with_message(client, db_session):
    # 실행
    finished = await import_rows(
        db_session,
        [{"messages": lookup_run("질문", "D1", "배송 중", "답")}],
        mapping={"kind": "runs", "messages": "messages", "outcome": "없는 칸"},
    )

    # 확인
    assert finished.status == "failed"
    assert "'없는 칸' 열이 원본에 없습니다" in finished.error
