"""평가 내장 예시 데이터 테스트: 넣어서(보통 가져오기 길) 심은 문제가 정답지의 수만큼 진단에 보이는지 본다."""

import json

from fastapi import status
from sqlalchemy import select

from tada.modules.evaluation import analysis
from tada.modules.evaluation import examples as examples_service
from tada.modules.evaluation.jobs import run_analysis_job, run_import_job
from tada.system import jobs
from tada.system.models import Import, Job

API = "/api/v1/evaluation"


def _answers(key: str) -> dict:
    path = examples_service.EXAMPLE_DATA_DIR / f"{key}.answers.json"
    return json.loads(path.read_text(encoding="utf-8"))


async def _install(client, db_session, key: str) -> int:
    """예시를 넣고 그 데이터셋의 가져오기를 모두 끝까지 돌린다(학습 데이터 포함). 데이터셋 번호."""
    response = await client.post(f"{API}/examples/{key}")
    assert response.status_code == status.HTTP_201_CREATED, response.text
    dataset_id = int(response.json()["dataset_id"])
    queued = (
        await db_session.scalars(
            select(Job).where(Job.dataset_id == dataset_id, Job.kind == "import").order_by(Job.id)
        )
    ).all()
    for job in queued:
        await run_import_job(job)
    return dataset_id


def _checks(overview: dict) -> dict:
    return {check["key"]: check for check in overview["checks"]}


async def test_list_examples_shows_entries_with_planted_problems(client):
    # 실행
    response = await client.get(f"{API}/examples")

    # 확인
    items = response.json()
    assert [item["key"] for item in items] == ["agent", "search"]
    assert items[0]["planted"]
    assert items[1]["planted"] == []


async def test_install_agent_shows_planted_problems(client, db_session):
    # 준비
    answers = _answers("agent")

    # 실행
    dataset_id = await _install(client, db_session, "agent")
    overview = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()

    # 확인: 과제 · 실행 수와 규칙 · 사람 정답으로 재는 검사가 정답지와 같다
    assert overview["tasks"] == answers["tasks"]
    assert overview["runs"] == answers["runs"]
    assert overview["references"] > 0
    checks = _checks(overview)
    expected = answers["checks"]
    assert checks["duplicate"]["count"] == expected["duplicate"]
    assert checks["tool_format"]["count"] == expected["tool_format"]
    assert checks["unjudged"]["count"] == expected["unjudged"]
    assert checks["rater_agreement"]["total"] == expected["rater_agreement"]["total"]
    assert checks["rater_agreement"]["count"] == expected["rater_agreement"]["disagree"]
    assert checks["rater_agreement"]["grade"] == "warn"
    skew = expected["failure_skew"]
    assert checks["failure_skew"]["count"] == skew["count"]
    assert checks["failure_skew"]["total"] == skew["failed"]
    assert checks["failure_skew"]["detail"] == "인자 근거"
    assert checks["failure_skew"]["grade"] == "warn"
    assert checks["too_easy"]["count"] == expected["too_easy"]["count"]
    assert checks["too_easy"]["total"] == expected["too_easy"]["total"]
    # 채점기는 가져온 점수다(분석 전)
    assert overview["judge"] == "import"
    waiting = {item["key"]: item["reason"] for item in overview["waiting"]}
    assert waiting["contaminated"] == "분석 전"


async def test_agent_analysis_without_models_finds_verbatim_leaks(client, db_session):
    # 준비: 임베딩 · 판정 모델이 없어도 학습 데이터가 있으면 8-gram 대조는 한다
    answers = _answers("agent")
    dataset_id = await _install(client, db_session, "agent")

    # 실행
    state = await analysis.start_analysis(db_session, dataset_id=dataset_id)
    assert state.run is not None and state.run.job_id is not None
    job = await jobs.get_job(db_session, job_id=state.run.job_id)
    await run_analysis_job(job)
    overview = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()

    # 확인
    checks = _checks(overview)
    assert checks["contaminated"]["count"] == answers["checks"]["contaminated_ngram"]
    assert checks["contaminated"]["grade"] == "bad"
    waiting = {item["key"]: item["reason"] for item in overview["waiting"]}
    assert waiting["order_flip"] == "판정 모델 미연결"


async def test_install_search_is_clean(client, db_session):
    # 실행
    dataset_id = await _install(client, db_session, "search")
    overview = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()

    # 확인: 시험지 검사가 모두 통과다(학습 데이터 · 채점기 · 두 평가자가 없는 검사는 기다림).
    # 작은 데이터라 채점기가 배울 실패 예가 유형마다 모자란 것만 남는다(채점기 학습 데이터의 빈 곳).
    not_good = {
        check["key"]: check["grade"] for check in overview["checks"] if check["grade"] != "good"
    }
    assert not_good == {"failure_examples": "warn"}
    assert overview["now_stage"] == 2
    imports = (
        await db_session.scalars(select(Import).where(Import.dataset_id == dataset_id))
    ).all()
    assert len(imports) == 1
