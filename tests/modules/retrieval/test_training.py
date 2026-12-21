"""검색 학습 테스트: 계획(막는 까닭 · 직접 정한 칸) · 시작(422 · 409) · 실행(메모리 확인 → 베이스 재기 → 학습 → 결과 저장) ·
베이스 점수 다시 쓰기 · 배치 반으로 · 견주기 · 질의로 보기 · API(상태 · 결과 · 자세히 · 묶음 · 써 보기).

학습 프로세스는 PyTorch 없이 도는 가짜 파이썬 글(-c)로 바꾼다. 가짜는 정답을 늘 위로 올리되,
평가 질의 가운데 '어려운'이 든 질의는 베이스에서 3위 · 학습한 버전에서 1위로, '놓침'이 든 질의는 둘 다 12위로 낸다.
메모리 확인은 배치가 TADA_FAKE_PROBE_MAX_BATCH보다 크면 모자람(ok false)을 낸다.
"""

import asyncio
import math
import sys
from dataclasses import replace

import pytest
from fastapi import status
from sqlalchemy import func, select
from sqlalchemy import text as sql_text

from tada.modules.retrieval import comparing, records, schemas, training
from tada.modules.retrieval.jobs import run_training_job
from tada.modules.retrieval.models import (
    BaseScore,
    Document,
    Judgment,
    ModelResult,
    Query,
)
from tada.system import base_models, devices, serving
from tada.system import training as training_service
from tada.system.config import get_settings
from tada.system.db import get_sessionmaker
from tada.system.devices import Device
from tada.system.exceptions import ConflictError, InvalidInputError
from tada.system.models import Dataset, HelperRunStatus, Job, Split, TrainedModel, TrainingStatus
from tada.system.text import make_text_hash
from tests.modules.retrieval.helpers import make_splits
from tests.system.helpers import place_default_base, search_server_transport

API = "/api/v1/retrieval"

FAKE_TRAINER = """
import json, os, sys
from pathlib import Path
spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
mode = spec["mode"]
log = Path(os.environ["TADA_FAKE_TRAINER_DIR"]) / "modes"
log.open("a").write(f"{mode}:{spec['batch']} ")
if mode == "probe":
    limit = int(os.environ.get("TADA_FAKE_PROBE_MAX_BATCH") or 0)
    ok = not limit or spec["batch"] <= limit
    (spec_path.parent / "result.json").write_text(json.dumps(
        {"ok": ok, "peak_bytes": 2048, "tokens": spec["doc_max_len"] - 2, "seconds": 1.0}))
    sys.exit(0)
results = []
for row in spec["eval"]:
    positives = [int(k) for k in row["grades"]]
    first = positives[0]
    rank = 1
    if "어려운" in row["text"]:
        rank = 3 if mode == "eval" else 1
    if "놓침" in row["text"]:
        rank = 12
    others = [i for i in range(len(spec["documents"])) if i not in positives]
    top = others[: rank - 1] + [first] + others[rank - 1 :]
    results.append({"top": [[i, round(0.9 - n * 0.05, 4)] for n, i in enumerate(top[:10])],
                    "ranks": {str(first): rank}})
print(json.dumps({"phase": "train", "done": 1, "total": 2}), flush=True)
result = {"eval": results, "seconds": 2.0, "peak_bytes": 4096, "pooling": "cls"}
if mode == "train":
    model = spec_path.parent / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    (model / "vectors.npy").write_bytes(b"0")
    result.update({"curve": {"train": [1.2, 0.8], "valid": [1.0, 0.9]}, "ndcg": [0.8, 0.9, 0.95],
                   "best_epoch": 2, "steps": 4})
(spec_path.parent / "result.json").write_text(json.dumps(result))
"""
TRAINER_COMMAND = [sys.executable, "-c", FAKE_TRAINER]

FAKE_DEVICES = [
    Device(
        key="mps",
        label="Apple GPU",
        name="Apple M4",
        total_bytes=64 * 1024**3,
        free_bytes=48 * 1024**3,
    ),
    Device(
        key="cpu", label="CPU", name="10코어", total_bytes=64 * 1024**3, free_bytes=48 * 1024**3
    ),
]


@pytest.fixture(autouse=True)
def ready_to_train(monkeypatch, tmp_path):
    """bge-m3를 받아 둔 것처럼 두고, 패키지 · 장치는 가짜, 가짜 학습 프로세스의 기록 폴더를 둔다."""
    place_default_base(monkeypatch, tmp_path / "base", default=base_models.BGE_M3)
    monkeypatch.setattr(training_service, "missing_packages", list)
    monkeypatch.setattr(devices, "list_devices", lambda: FAKE_DEVICES)
    monkeypatch.setenv("TADA_FAKE_TRAINER_DIR", str(tmp_path))
    yield
    for dataset_dir in (
        get_settings().embedded_models_path / training_service.TRAINED_DIR_NAME
    ).glob("*"):
        training_service.remove_dataset_models(get_settings(), dataset_id=int(dataset_dir.name))


async def make_corpus(
    db_session,
    *,
    name: str = "질의와 오답",
    train: int = 24,
    evals: tuple[str, ...] = (
        "평가 쉬운 질의 하나",
        "평가 어려운 질의 둘",
        "평가 놓침 질의 셋",
    ),
) -> Dataset:
    """질의마다 정답 문서 하나 · 오답 문서 하나. 학습 질의 train개, 평가 질의는 evals의 글."""
    dataset = Dataset(module="retrieval", name=name)
    db_session.add(dataset)
    await db_session.flush()
    split_ids = await make_splits(db_session, dataset_id=dataset.id)
    texts = [(f"학습 질의 {index}", "train") for index in range(train)]
    texts += [(text, "eval") for text in evals]
    for text, split in texts:
        positive = Document(
            dataset_id=dataset.id,
            text=f"{text}의 정답 문서",
            text_hash=make_text_hash(f"{text}의 정답 문서"),
            input_hash=make_text_hash(f"{text}의 정답 문서"),
        )
        negative = Document(
            dataset_id=dataset.id,
            text=f"{text}와 비슷한 오답 문서",
            text_hash=make_text_hash(f"{text}와 비슷한 오답 문서"),
            input_hash=make_text_hash(f"{text}와 비슷한 오답 문서"),
        )
        query = Query(
            dataset_id=dataset.id,
            text=text,
            text_hash=make_text_hash(text),
            split_id=split_ids[split],
        )
        db_session.add_all([positive, negative, query])
        await db_session.flush()
        db_session.add_all(
            [
                Judgment(
                    dataset_id=dataset.id, query_id=query.id, document_id=positive.id, grade=1
                ),
                Judgment(
                    dataset_id=dataset.id, query_id=query.id, document_id=negative.id, grade=0
                ),
            ]
        )
    await db_session.commit()
    return dataset


async def run_job(db_session, run_id: int) -> None:
    """학습 작업을 가짜 학습 프로세스로 끝까지 돈다."""
    job = await db_session.scalar(select(Job).where(Job.params["run_id"].as_integer() == run_id))
    await run_training_job(job, command=TRAINER_COMMAND)
    # 세션의 옛 객체를 떼어 다음 읽기가 작업이 쓴 값을 보게 한다(뗀 객체의 읽은 칸은 그대로 쓴다).
    db_session.expunge_all()


# ---------- 계획 ----------


async def test_training_plan_counts_queries_and_defaults_to_bge_m3(db_session):
    # 준비
    dataset = await make_corpus(db_session)

    # 실행
    plan = await training.training_plan(db_session, dataset_id=dataset.id, device="mps")

    # 확인: 학습 24 · 평가 3 · 문서 54, 베이스는 bge-m3, 배치는 장치마다, 아직 막지 않음
    assert (plan.train_queries, plan.eval_queries, plan.documents) == (24, 3, 54)
    assert plan.base_model == "BAAI/bge-m3"
    assert plan.settings.batch == training.BATCH_BY_KIND["mps"]
    assert plan.settings.negatives == training.NEGATIVES
    assert plan.blocked is None
    assert plan.has_base_score is False


async def test_plan_api_uses_selected_device_for_automatic_settings(
    client, db_session, monkeypatch
):
    dataset = await make_corpus(db_session)
    cuda = replace(FAKE_DEVICES[0], key="cuda:0", label="GPU 0")
    monkeypatch.setattr(devices, "list_devices", lambda: [cuda, FAKE_DEVICES[1]])
    url = f"{API}/datasets/{dataset.id}/training/plan"

    default = (await client.get(url)).json()
    selected = (await client.get(url, params={"device": "cpu"})).json()
    manual = (await client.get(url, params={"device": "cpu", "batch": 3})).json()
    unknown = await client.get(url, params={"device": "cuda:7"})

    assert default["settings"]["batch"] == training.BATCH_BY_KIND["cuda"]
    assert selected["auto"] == selected["settings"] == default["device_auto"]["cpu"]
    assert selected["settings"]["batch"] == training.BATCH_BY_KIND["cpu"]
    assert selected["manual"] == []
    assert manual["auto"] == selected["auto"]
    assert manual["settings"]["batch"] == 3
    assert manual["manual"] == ["batch"]
    assert unknown.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_training_plan_offers_no_device_until_settings_fit_memory(db_session, monkeypatch):
    dataset = await make_corpus(db_session)
    plan = await training.training_plan(db_session, dataset_id=dataset.id, device="cpu")
    cpu_need = next(row.need_bytes for row in plan.devices if row.key == "cpu")
    cpu = Device(key="cpu", label="CPU", name="10코어", free_bytes=cpu_need - 1)
    monkeypatch.setattr(devices, "list_devices", lambda: [cpu])

    blocked = await training.training_plan(db_session, dataset_id=dataset.id)
    assert blocked.blocked == training.NO_DEVICE_FITS_MESSAGE
    assert not blocked.devices[0].recommended
    assert blocked.settings == blocked.device_auto["cpu"]
    with pytest.raises(InvalidInputError, match="배치"):
        await training.start_training(db_session, dataset_id=dataset.id, device="cpu")

    smaller = await training.training_plan(db_session, dataset_id=dataset.id, manual={"batch": 2})
    assert smaller.blocked is None
    assert smaller.devices[0].recommended


async def test_training_plan_blocks_without_eval_queries_or_enough_training_queries(db_session):
    # 준비
    no_eval = await make_corpus(db_session, name="평가 없음", evals=())
    too_few = await make_corpus(db_session, name="적음", train=5)

    # 실행
    first = await training.training_plan(db_session, dataset_id=no_eval.id)
    second = await training.training_plan(db_session, dataset_id=too_few.id)

    # 확인
    assert first.blocked == training.NO_EVAL_MESSAGE
    assert second.blocked == training.TOO_FEW_MESSAGE


async def test_training_plan_lists_split_roles_and_follows_chosen_ones(db_session):
    # 준비: 학습 24 · 평가 3, 검증용 분할을 하나 더 만들어 학습 질의 4개를 옮긴다
    dataset = await make_corpus(db_session)
    dev = Split(dataset_id=dataset.id, name="validation", position=3)
    db_session.add(dev)
    await db_session.flush()
    moved = list(
        await db_session.scalars(
            select(Query).where(Query.dataset_id == dataset.id, Query.text.like("학습 질의 1%"))
        )
    )[:4]
    for query in moved:
        query.split_id = dev.id
    await db_session.commit()
    ids = {
        split.name: split.id
        for split in await db_session.scalars(select(Split).where(Split.dataset_id == dataset.id))
    }

    # 실행: 용도대로 · 검증용을 평가에 · 평가용을 안 씀
    by_name = await training.training_plan(db_session, dataset_id=dataset.id)
    dev_as_eval = await training.training_plan(
        db_session,
        dataset_id=dataset.id,
        chosen_splits=[f"{ids['train']}:train", f"{ids['validation']}:eval", f"{ids['test']}:eval"],
    )
    no_eval = await training.training_plan(
        db_session, dataset_id=dataset.id, chosen_splits=[f"{ids['train']}:train"]
    )

    # 확인
    assert {row.name: (row.role, row.count) for row in by_name.splits} == {
        "train": ("train", 20),
        "test": ("eval", 3),
        "validation": ("dev", 4),
    }
    assert (by_name.dev_queries, by_name.eval_queries) == (4, 3)
    assert dev_as_eval.eval_queries == 7
    assert no_eval.blocked == training.NO_EVAL_MESSAGE


async def test_synthetic_queries_in_a_split_chosen_for_eval_are_left_out(db_session):
    # 준비: 원본 질의가 있는 데이터셋의 학습용 분할에 AI가 만든 질의 3개
    dataset = await make_corpus(db_session)
    synthetic = list(
        await db_session.scalars(
            select(Query).where(Query.dataset_id == dataset.id, Query.text.like("학습 질의 2%"))
        )
    )[:3]
    for query in synthetic:
        query.source = "synthetic"
    await db_session.commit()
    ids = {
        split.name: split.id
        for split in await db_session.scalars(select(Split).where(Split.dataset_id == dataset.id))
    }

    # 실행: 학습용 분할을 평가로, 평가용 분할을 학습으로
    plan = await training.training_plan(
        db_session,
        dataset_id=dataset.id,
        chosen_splits=[f"{ids['train']}:eval", f"{ids['test']}:train"],
    )

    # 확인: AI가 만든 질의로는 평가하지 않는다(평가 21 · 뺌 3)
    assert plan.eval_queries == 21
    assert plan.synthetic_eval == 0
    assert plan.dropped == 3


async def test_training_plan_applies_manual_settings_and_rejects_out_of_range(db_session):
    # 준비
    dataset = await make_corpus(db_session)

    # 실행
    plan = await training.training_plan(
        db_session, dataset_id=dataset.id, manual={"lr": 2.5e-5, "negatives": 3}, device="cpu"
    )

    # 확인: 직접 정한 칸만 바뀌고, 범위 밖은 422
    assert (plan.settings.lr, plan.settings.negatives) == (2.5e-5, 3)
    assert plan.manual == ["lr", "negatives"]
    with pytest.raises(InvalidInputError, match="오답 수"):
        await training.training_plan(db_session, dataset_id=dataset.id, manual={"negatives": 99})


async def test_eval_counts_an_unjudged_copy_of_the_positive_as_correct(db_session):
    # 준비: 평가 질의의 정답과 글이 같은 문서가 하나 더 있다(판정 없음)
    dataset = await make_corpus(db_session)
    query = await db_session.scalar(select(Query).where(Query.text == "평가 쉬운 질의 하나"))
    positive = await db_session.scalar(
        select(Document)
        .join(Judgment, Judgment.document_id == Document.id)
        .where(Judgment.query_id == query.id, Judgment.grade == 1)
    )
    copy = Document(
        dataset_id=dataset.id,
        text=positive.text,
        text_hash=positive.text_hash,
        input_hash=positive.input_hash,
    )
    db_session.add(copy)
    await db_session.commit()

    # 실행
    data = await training.training_data(db_session, dataset_id=dataset.id)

    # 확인: 평가 정답에는 같은 글도 들고(둘이 한 정답 묶음), 학습 질의의 정답에는 들지 않는다(오답에서 뺄 뿐)
    row = next(item for item in data.eval if item.query_id == query.id)
    assert set(row.grades) == {positive.id, copy.id}
    assert row.units[positive.id] == row.units[copy.id]
    assert all(copy.id not in item.grades for item in data.train)


def test_score_query_counts_copies_of_one_answer_once():
    # 준비: 같은 글 30개(한 묶음 7)가 정답이고 위 1~10위를 모두 복사본이 차지한다
    copies = list(range(7, 37))
    grades = {document: 1 for document in copies}
    units = {document: 7 for document in copies}
    ranks = {document: index + 1 for index, document in enumerate(copies)}

    # 실행
    folded = training.score_query(ranks, grades, units)
    unfolded = training.score_query(ranks, grades)

    # 확인: 묶음으로 세면 정답 하나를 1위에서 찾은 것, 복사본마다 세면 Recall@10이 10/30
    assert (folded.rank, folded.recall, folded.ndcg, folded.reciprocal) == (1, 1.0, 1.0, 1.0)
    assert unfolded.recall == round(10 / 30, 4)


def test_score_query_gives_no_gain_to_a_second_copy_of_the_same_answer():
    # 준비: 정답 묶음 셋. A의 복사본이 1~8위, B가 9위, C가 15위
    grades = {**{document: 1 for document in range(1, 9)}, 20: 1, 30: 1}
    units = {**{document: 1 for document in range(1, 9)}, 20: 20, 30: 30}
    ranks = {**{document: document for document in range(1, 9)}, 20: 9, 30: 15}

    # 실행
    score = training.score_query(ranks, grades, units)

    # 확인: 찾은 묶음 2/3, nDCG@10은 1위 · 9위의 이득을 정답 셋의 이상값으로 나눈 것
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert score.recall == round(2 / 3, 4)
    assert score.ndcg == round((1 + 1 / math.log2(10)) / ideal, 4)


# ---------- 실행 ----------


async def test_training_measures_the_base_then_trains_and_stores_results(db_session):
    # 준비
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")

    # 실행
    await run_job(db_session, run.id)

    # 확인: 메모리 확인 → 베이스 재기 → 학습, 버전은 nDCG@10이 점수이고 평가 질의마다 결과 한 줄
    model = await training_service.get_model(db_session, dataset_id=dataset.id, number=1)
    assert model.status == TrainingStatus.DONE
    assert model.settings["task"] == training_service.TASK_EMBEDDING
    assert [item["name"] for item in model.metrics["board"]] == ["nDCG@10", "Recall@10", "MRR@10"]
    assert model.metrics["rank_buckets"] == {"1": 2, "2-3": 0, "4-10": 0, "11-100": 1, "100+": 0}
    assert model.score == model.metrics["ndcg_at_10"]
    assert model.metrics["base"]["rank_buckets"]["2-3"] == 1
    count = await db_session.scalar(
        select(func.count())
        .select_from(ModelResult)
        .where(ModelResult.trained_model_id == model.id)
    )
    assert count == 3
    base = await db_session.scalar(select(BaseScore).where(BaseScore.dataset_id == dataset.id))
    assert base is not None and base.base_model == "BAAI/bge-m3"
    assert model.folder is not None
    refreshed = await training.latest_training_run(db_session, dataset_id=dataset.id)
    assert refreshed.status == HelperRunStatus.DONE


async def test_second_training_reuses_the_base_score_of_the_same_data(db_session, tmp_path):
    # 준비
    dataset = await make_corpus(db_session)
    first = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, first.id)

    # 실행
    second = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, second.id)

    # 확인: 베이스는 한 번만 잰다(eval은 한 번), 버전은 둘
    modes = (tmp_path / "modes").read_text().split()
    assert [mode.split(":")[0] for mode in modes].count("eval") == 1
    models = await training_service.list_models(db_session, dataset_id=dataset.id)
    assert [m.number for m in models if m.status == TrainingStatus.DONE] == [2, 1]


async def test_training_halves_the_batch_when_memory_runs_out(db_session, monkeypatch, tmp_path):
    # 준비: 배치 2까지만 들어간다
    monkeypatch.setenv("TADA_FAKE_PROBE_MAX_BATCH", "2")
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")

    # 실행
    await run_job(db_session, run.id)

    # 확인: 8 → 4 → 2로 줄여 학습하고 버전에 남긴다
    probes = [mode for mode in (tmp_path / "modes").read_text().split() if mode.startswith("probe")]
    assert probes == ["probe:8", "probe:4", "probe:2"]
    model = await training_service.get_model(db_session, dataset_id=dataset.id, number=1)
    assert model.settings["batch"] == 2
    assert model.settings["memory"]["halved"] == 2


async def test_start_training_rejects_a_blocked_plan_and_a_running_helper(db_session):
    # 준비
    blocked_id = (await make_corpus(db_session, name="평가 없음", evals=())).id
    dataset_id = (await make_corpus(db_session)).id
    await training.start_training(db_session, dataset_id=dataset_id, device="mps")

    # 실행 · 확인: 막힌 계획 · 없는 장치는 422, 도는 학습이 있으면 409
    with pytest.raises(InvalidInputError, match="평가에 쓸 질의"):
        await training.start_training(db_session, dataset_id=blocked_id, device="mps")
    with pytest.raises(InvalidInputError, match="없는 장치"):
        await training.start_training(db_session, dataset_id=dataset_id, device="cuda:7")
    with pytest.raises(ConflictError):
        await training.start_training(db_session, dataset_id=dataset_id, device="mps")


# ---------- 견주기 · 질의로 보기 ----------


async def _two_versions(db_session) -> Dataset:
    dataset = await make_corpus(db_session)
    for _ in range(2):
        run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
        await run_job(db_session, run.id)
    return dataset


async def test_compare_counts_cells_by_the_first_place(db_session):
    # 준비: 두 버전 모두 '놓침' 질의만 틀림(같은 다른 문서를 1위로)
    dataset = await _two_versions(db_session)

    # 실행
    result = await comparing.compare(db_session, dataset_id=dataset.id, a=2, b=1)

    # 확인
    assert (result.eval_count, result.both_right, result.both_wrong) == (3, 2, 1)
    assert (result.a_only, result.b_only, result.same_wrong) == (0, 0, 1)
    assert result.p == 1.0 and result.same
    with pytest.raises(InvalidInputError):
        await comparing.compare(db_session, dataset_id=dataset.id, a=1, b=1)


async def test_items_marks_a_query_whose_versions_all_pick_the_same_wrong_document(db_session):
    # 준비
    dataset = await _two_versions(db_session)

    # 실행
    result = await comparing.items(
        db_session,
        dataset_id=dataset.id,
        numbers=[2, 1],
        in_eval=True,
        kind="wrong",
        limit=50,
        offset=0,
    )

    # 확인: '놓침' 질의 하나가 판정 의심, 고를 답은 그 1위 문서
    assert result.counts[comparing.KIND_SUSPECT] == 1
    assert [item.text for item in result.items] == ["평가 놓침 질의 셋"]
    assert len(result.labels) == 1 and result.items[0].pick_ids[0] == result.labels[0][0]


async def test_compare_refuses_versions_of_different_data(db_session):
    # 준비
    dataset = await _two_versions(db_session)
    model = await training_service.get_model(db_session, dataset_id=dataset.id, number=1)
    model.data_key = "다른지문"
    await db_session.commit()

    # 실행 · 확인
    with pytest.raises(InvalidInputError, match="데이터가 다른"):
        await comparing.compare(db_session, dataset_id=dataset.id, a=2, b=1)


# ---------- API ----------


async def test_training_api_reads_state_results_detail_and_groups(client, db_session):
    # 준비
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, run.id)

    # 실행
    state = await client.get(f"{API}/datasets/{dataset.id}/training")
    results = await client.get(f"{API}/datasets/{dataset.id}/training/models/1/results?result=miss")
    query_id = results.json()["rows"][0]["query_id"]
    detail = await client.get(f"{API}/datasets/{dataset.id}/training/models/1/results/{query_id}")
    groups = await client.get(f"{API}/datasets/{dataset.id}/training/models/1/groups?by=length")
    missing = await client.get(f"{API}/datasets/{dataset.id}/training/models/1/results/999999")

    # 확인
    assert state.status_code == status.HTTP_200_OK
    body = state.json()
    assert body["best"] is None  # 세 질문으로는 자동 채택하지 않는다.
    assert body["models"][0]["metrics"]["comparison"]["paired"] == 3
    assert body["models"][0]["metrics"]["comparison"]["verified"] is False
    assert "per_query" not in body["bases"][0]["metrics"]
    assert body["bases"][0]["base_model"] == "BAAI/bge-m3"
    assert body["models"][0]["metrics"]["board"][0]["name"] == "nDCG@10"
    assert results.json()["counts"] == {"all": 3, "not_first": 1, "miss": 1}
    assert results.json()["rows"][0]["rank"] == 12
    assert detail.json()["rank"] == 12 and len(detail.json()["top"]) == 10
    assert sum(row["queries"] for row in groups.json()) == 3
    assert missing.status_code == status.HTTP_404_NOT_FOUND


async def test_training_api_returns_422_for_out_of_range_and_409_for_search_when_not_loaded(
    client, db_session
):
    # 준비
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, run.id)

    # 실행
    plan = await client.get(f"{API}/datasets/{dataset.id}/training/plan?batch=999")
    start = await client.post(
        f"{API}/datasets/{dataset.id}/training", json={"device": "mps", "settings": {"epochs": 0}}
    )
    search = await client.post(
        f"{API}/datasets/{dataset.id}/training/models/1/search",
        json={"text": "평가 쉬운 질의 하나"},
    )

    # 확인
    assert plan.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert start.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert search.status_code == status.HTTP_409_CONFLICT


async def test_search_attaches_judgments_when_the_query_is_in_the_data(db_session, monkeypatch):
    # 준비: 학습한 버전을 로드하고 가짜 모델 서버가 문서 번호를 낸다
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, run.id)
    query = await db_session.scalar(select(Query).where(Query.text == "평가 쉬운 질의 하나"))
    positive = await db_session.scalar(
        select(Judgment.document_id).where(Judgment.query_id == query.id, Judgment.grade == 1)
    )
    await serving.load(
        db_session,
        settings=get_settings(),
        dataset_id=dataset.id,
        number=1,
        device="cpu",
        training_active=False,
    )
    monkeypatch.setattr("tests.system.helpers.SEARCH_HITS", [[positive, 0.9]])
    real = serving.search

    async def search(db, **kwargs):
        return await real(db, transport=search_server_transport(), **kwargs)

    monkeypatch.setattr(serving, "search", search)

    # 실행
    answer = await training.search(
        db_session, dataset_id=dataset.id, number=1, text="평가 쉬운 질의 하나", top=5
    )

    # 확인: 같은 질의가 데이터에 있어 판정 · 쪽을 붙인다
    assert answer.query_id == query.id and answer.split == "test"
    assert answer.hits[0].document_id == positive and answer.hits[0].grade == 1
    assert answer.documents_now == 54


async def test_deleting_a_version_record_removes_its_results(db_session):
    # 준비
    dataset = await make_corpus(db_session)
    run = await training.start_training(db_session, dataset_id=dataset.id, device="mps")
    await run_job(db_session, run.id)
    model = await training_service.get_model(db_session, dataset_id=dataset.id, number=1)

    # 실행
    await db_session.delete(await db_session.get(TrainedModel, model.id))
    await db_session.commit()

    # 확인: 평가 결과는 버전과 함께 지워진다(CASCADE)
    left = await db_session.scalar(select(func.count()).select_from(ModelResult))
    assert left == 0


async def test_retrieval_edit_invalidates_baseline(db_session, ready_to_train):
    db = db_session
    d = await make_corpus(db)
    before = await training.training_data(db, dataset_id=d.id)
    run = await training.start_training(db, dataset_id=d.id, device="cpu")
    await run_job(db, run.id)
    q = await db.get(Query, before.eval[0].query_id)
    await records.update_query(
        db,
        query_id=q.id,
        data=schemas.QueryUpdate(row_version=q.row_version, text="완전히 다른 검색 문자열"),
    )
    after = await training.training_data(db, dataset_id=d.id)
    plan = await training.training_plan(db, dataset_id=d.id, device="cpu")
    assert (before.data_key != after.data_key, plan.has_base_score) == (True, False)


async def test_training_data_32768_queries(db_session):
    d = await make_corpus(db_session, train=0, evals=())
    sid = await db_session.scalar(
        select(Split.id).where(Split.dataset_id == d.id, Split.name == "train")
    )
    await db_session.execute(
        sql_text(
            "insert into retrieval_queries (dataset_id,split_id,text,text_hash) "
            "select :d, :sid, 'q'|| i, md5(i::text) from generate_series(1,32768) i"
        ),
        {"d": d.id, "sid": sid},
    )
    await db_session.commit()
    data = await training.training_data(db_session, dataset_id=d.id)
    # 분할을 읽은 다음 정답 없는 질의가 모두 걸러진다.
    assert not data.train


@pytest.mark.parametrize("kind", ["query", "document"])
async def test_concurrent_edits_reject_the_second_writer(db_session, kind):
    dataset = await make_corpus(db_session)
    table = Query if kind == "query" else Document
    item = await db_session.scalar(
        select(table).where(table.dataset_id == dataset.id).order_by(table.id)
    )
    version = item.row_version
    barrier = asyncio.Barrier(2)

    async def change(body):
        async with get_sessionmaker()() as db:
            await barrier.wait()
            if kind == "query":
                await records.update_query(
                    db, query_id=item.id, data=schemas.QueryUpdate(row_version=version, text=body)
                )
            else:
                await records.update_document(
                    db,
                    document_id=item.id,
                    data=schemas.DocumentUpdate(row_version=version, text=body),
                )
            return body

    results = await asyncio.gather(
        change("첫 편집"), change("두 번째 편집"), return_exceptions=True
    )
    await db_session.refresh(item)
    assert sum(isinstance(result, ConflictError) for result in results) == 1
    assert item.text in results and item.row_version == version + 1
