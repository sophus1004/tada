"""검색 근거 정리와 대표 후보 판정의 경계 조건."""

from datetime import date
from types import SimpleNamespace

import pytest

from tada.modules.retrieval import preview, search_order, training
from tada.modules.retrieval.search_index import Match
from tada.system import training as system_training
from tada.system.models import TrainedModel, TrainingStatus


def test_dates_are_scoped_to_the_query_and_do_not_use_unrelated_numbers():
    order = search_order.Order(
        {
            1: "2024년판 · 2024년 말 적용 종료",
            2: "2026년 시행 · 현재 적용",
            3: "시행 2027-01-01",
            4: "2024원",
        },
        None,
        date(2026, 6, 1),
    )
    matches = [Match(i, 0.9) for i in range(1, 5)]
    assert order.rank("지금 요금", matches)[0].document_id == 2
    assert order.rank("2024년에는?", matches)[0].document_id == 1
    assert order.rank("2027-03-01 기준", matches)[0].document_id == 3
    assert order.rank("2024년과 지금 비교", matches) == matches
    assert order.rank("24년도 자료", matches)[0].document_id == 1
    assert order.rank("24년간 누계", matches)[0].document_id == 2
    assert order.rank("2024년과 현행", matches) == matches
    assert order.rank("2024원", matches)[0].document_id == 2
    assert order.rank("2025-02-30", matches)[0].document_id == 2
    assert not matches[0].period
    assert search_order.period("회원 2024명").start is None
    assert search_order.period("2020년 시행, 2021년 시행").start is None


def test_counterpart_outside_candidates_keeps_both_parts_and_uncertain_scores():
    peer = SimpleNamespace(document_id=5)
    ix = SimpleNamespace(facts=[], superseded=set(), conflicts={1: [peer]}, counterparts={1: {5}})
    before = [Match(i, 0.5) for i in range(1, 5)]
    hits, unsplit = preview.organize(
        ["둘", "왼쪽", "오른쪽"],
        [before, [before[0]], [before[3]]],
        3,
        {n: str(n) for n in range(1, 6)},
        ix,
    )
    assert [m.document_id for m in hits] == [1, 4, 5]
    assert hits[2].score is None and hits[2].paired_with == 1
    assert [m.document_id for m in unsplit] == [1, 5, 2]
    assert not any(m.parts for m in before)


def test_equivalent_sources_are_kept_but_extra_facts_and_revisions_remain_separate():
    def fact(n, *docs):
        return SimpleNamespace(number=n, proofs=[(0, SimpleNamespace(document_id=d)) for d in docs])

    ix = SimpleNamespace(
        facts=[fact(1, 1, 2, 3, 4), fact(2, 3)], superseded={4}, conflicts={}, counterparts={}
    )
    order = search_order.Order({n: str(n) for n in range(1, 5)}, ix)
    results = order.finish([Match(i, None) for i in range(1, 5)], 3)
    assert [m.document_id for m in results] == [1, 3, 4]
    assert results[0].related == [2]


def test_length_report_counts_repeated_long_rows_and_respects_model_limit(monkeypatch, tmp_path):
    base = SimpleNamespace(folder=tmp_path, revision="local", max_tokens=128)
    monkeypatch.setattr(
        training.tokenizers, "count_folder_texts", lambda _, texts: list(map(len, texts))
    )
    result = training.length_check(["q"], ["doc", "abcd", "abcd"], base, 1, 3)
    assert result["documents_cut"] == 2 and result["document_needed"] == 4
    assert result["queries_cut"] == 0 and not result["estimated"]
    settings = training.auto_settings(device="cpu", longest_query=3, longest_doc=5, base=base)
    assert (settings.query_max_len, settings.doc_max_len) == (64, 128)


@pytest.mark.parametrize(
    "problem", ["", "overlap", "recall", "synthetic", "cut", "tie", "no_pair", "small"]
)
def test_only_paired_reliable_gains_become_default(problem):
    n = 30 if problem != "small" else 1
    rows = [
        SimpleNamespace(query_id=i, text=f"test {i}", synthetic=problem == "synthetic")
        for i in range(n)
    ]
    data = SimpleNamespace(eval=rows, leak_groups=int(problem == "overlap"))
    prior = {
        "per_query": {str(i): 0.4 for i in range(n)},
        "ndcg_at_10": 0.4,
        "recall_at_10": 0.8,
        "evaluated": n,
    }
    if problem == "no_pair":
        prior["per_query"].clear()
    scores = [
        training.QueryScore(
            1, 0.4 if problem == "tie" else 0.7, 0.6 if problem == "recall" else 0.9, 0.9
        )
        for _ in rows
    ]
    check = {"queries_cut": 0, "documents_cut": int(problem == "cut"), "estimated": False}
    result = training.comparison(prior, training.summarize(scores), scores, data, check)
    assert result["verified"] == (not problem)
    model = TrainedModel(
        number=1,
        status=TrainingStatus.DONE,
        metrics={"comparison": result},
        score=0.8,
        settings={"task": "embedding"},
        data_key="k",
        eval_count=n,
    )
    assert system_training.best_of([model]) is (None if problem else model)
    model.metrics = {}
    assert system_training.best_of([model]) is None


def _edition_rows(before: str, after: str, query="현재 요금은?"):
    order = search_order.Order({1: before, 2: after}, None, date(2026, 6, 15))
    return order.rank(query, [Match(1, 0.89), Match(2, 0.81)])


def test_only_switch_policy_when_it_has_taken_effect():
    first = "북부 지점 · 수수료 (시행 2024-09-01) 개인 신청 수수료는 900원입니다."
    next_rule = "북부 지점 · 수수료 (시행 2026-06-01) 개인 신청 수수료는 1200원입니다."
    current = _edition_rows(first, next_rule)
    assert [m.document_id for m in current] == [2, 1]
    assert current[0].editions == [1] and current[0].score == 0.81
    assert "추정" in current[0].period and "구판" in current[1].period
    for text in ("2026-05-31 기준", "2024년 당시 요금", "개정 전 요금", "구판 기준"):
        assert _edition_rows(first, next_rule, text)[0].document_id == 1
    assert _edition_rows(first, next_rule, "2026-06-01 기준")[0].document_id == 2
    assert _edition_rows(first, next_rule.replace("2026-06-01", "2026-06-16"))[0].document_id == 1
    assert not any(m.editions for m in _edition_rows(first, next_rule, "2024년과 현재의 차이"))
    assert (
        _edition_rows(
            "센터 수수료\n시행일: 2024-01-01\n발급비 500원",
            "센터 수수료\n시행일: 2026-01-01\n발급비 600원",
        )[0].document_id
        == 2
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "북부 지점 · 요금 (시행 2024-01-01) 기본료 500원",
            "남부 지점 · 요금 (시행 2026-01-01) 기본료 600원",
        ),
        (
            "북부 지점\n요금 (시행 2024-01-01) 기본료 500원",
            "남부 지점\n요금 (시행 2026-01-01) 기본료 600원",
        ),
        ("센터 입장 (시행 2024-01-01) 주중 6시간", "센터 입장 (시행 2026-01-01) 주말 3시간"),
        ("센터 입장 (시행 2024-01-01) 장애인 무료", "센터 입장 (시행 2026-01-01) 일반 300원"),
        ("센터 입장 (시행 2024-01-01) 일반 300원", "센터 입장 (시행 2024-01-01) 일반 400원"),
        ("센터 입장 (시행 2024-01-01) 5명 이상 무료", "센터 입장 (시행 2026-01-01) 10명 이상 무료"),
        ("센터 입장 (시행 2024-01-01) 1명당 500원", "센터 입장 (시행 2026-01-01) 2명당 500원"),
        ("센터 입장 (시행 2024-01-01) 1주 대여", "센터 입장 (시행 2026-01-01) 2시간 대여"),
        (
            "센터 입장 (시행 2024-01-01) 2시간 대여",
            "센터 입장 (시행 2026-01-01) 2시간 대여. 학생은 무료입니다.",
        ),
        ("센터 안내 (시행 2024-01-01) 기본료 500원", "센터 안내 (시행 2026-06-44) 기본료 600원"),
    ],
)
def test_different_conditions_are_not_assumed_to_be_revision(old, new):
    rows = _edition_rows(old, new)
    assert not any(m.editions for m in rows)
    assert rows[0].document_id == 1


def test_conflicts_are_not_replaced_by_an_estimate():
    ix = SimpleNamespace(facts=[], superseded=set(), conflicts={2: []}, counterparts={})
    bodies = {i: f"센터 안내 (시행 202{i}-01-01) 발급비 {i}천 원" for i in range(1, 3)}
    order = search_order.Order(bodies, ix, date(2026, 5, 1))
    assert not order.editions
    bodies[3] = bodies[2].replace("2천", "3천")
    assert not search_order.Order(bodies, None, date(2026, 5, 1)).editions


def test_exact_reviewed_site_is_preferred_only_in_the_same_scope():
    names = {"별빛 센터", "별빛북부 센터", "별빛 도서관"}
    bodies = {
        1: "\n\n별빛북부 센터 · 입장 규정",
        2: "별빛 도서관 · 대출 안내",
        3: "별빛 센터 · 입장 규정",
    }
    matches = [Match(i, 1 / i) for i in bodies]

    def ids(question, subjects=names):
        hits, _ = preview.organize([question], [matches], 3, bodies, None, subjects=subjects)
        return [h.document_id for h in hits]

    assert ids("별빛 센터에 몇 시에 들어갈 수 있나요?") == [3, 2, 1]
    assert ids("별빛 센터와 별빛북부 센터 입장 시간은?") == [1, 2, 3]
    assert ids("별빛북부와 별빛 센터 입장 시간은?") == [1, 2, 3]
    assert ids("새별빛 센터 입장 시간은?") == [1, 2, 3]
    assert ids("별빛 센터 입장 시간은?", set()) == [1, 2, 3]
    bodies[3] += " (2020년 말 적용 종료)"
    assert ids("별빛 센터 입장 시간은?") == [1, 2, 3]
