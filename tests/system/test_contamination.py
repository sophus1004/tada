"""평가셋 오염 대조 테스트: 8-gram 몫이 절반을 넘으면 겹침, 짧은 문항은 통째로 이어져 있을 때만,
뜻으로 견줄 후보는 임베딩 코사인이 하한을 넘는 평가 문항(가까운 쌍부터), LLM 판정은 두 순서의 답이 같을 때만."""

import json

import httpx
import numpy as np

from tada.system import contamination
from tada.system.models import Connection
from tests.system.helpers import LLM_KEY, LLM_URL

# 평가 문항들 (번호, 글)
EVAL = [
    (1, "다음 문장을 읽고 글쓴이가 가장 강조하는 생각을 한 문장으로 쓰시오 오늘은 비가 온다"),
    (2, "대한민국의 수도는 어디입니까"),
    (3, "안녕하세요"),
]


def test_best_match_finds_training_text_that_copies_most_of_an_eval_item():
    # 준비
    index = contamination.EvalIndex(EVAL)
    copied = "문제: 다음 문장을 읽고 글쓴이가 가장 강조하는 생각을 한 문장으로 쓰시오 오늘은 비가 온다. 답은?"

    # 실행
    match = index.best_match(copied)

    # 확인
    assert match is not None
    assert match.eval_id == 1
    assert match.coverage == 1.0


def test_best_match_ignores_small_overlap_and_too_short_items():
    # 준비
    index = contamination.EvalIndex(EVAL)
    unrelated = "오늘은 비가 온다고 해서 우산을 챙겼다. 안녕하세요 하고 인사했다."

    # 실행 · 확인: 앞 문항과 몇 낱말만 겹치고, '안녕하세요'(3낱말 미만)는 보지 않는다
    assert index.best_match(unrelated) is None
    assert len(index) == 2


def test_best_match_finds_short_item_only_when_its_words_appear_together():
    # 준비
    index = contamination.EvalIndex(EVAL)

    # 실행
    found = index.best_match("퀴즈입니다. 대한민국의 수도는 어디입니까? 맞혀 보세요")
    apart = index.best_match("대한민국의 역사와 수도 서울은 어디입니까")

    # 확인
    assert found == contamination.Match(eval_id=2, coverage=1.0)
    assert apart is None


def test_semantic_candidates_keep_close_eval_items_from_the_nearest_pair():
    # 준비: 학습 글 둘, 평가 문항 둘. 학습 0은 문항 0과 0.95 · 문항 1과 0.29, 학습 1은 문항 0과 0 · 문항 1과 0.954.
    train = np.array([[0.95, 0.3122, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    evals = np.array([[1.0, 0.0, 0.0], [0.3, 0.0, 0.954]], dtype=np.float32)

    # 실행
    found = contamination.semantic_candidates(train, evals)

    # 확인: 하한(0.65)을 넘는 쌍만, 가까운 것부터
    assert [(c.train, c.eval) for c in found] == [(1, 1), (0, 0)]
    assert found[0].similarity > found[1].similarity


def _same_llm(decide) -> httpx.MockTransport:
    """가짜 LLM: 묶음의 쌍마다 decide(학습 지시, 자리)로 same을 답한다."""

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        blocks = body["messages"][-1]["content"].split("\n\n")
        rows = [
            {
                "ref": block.split("\n", 1)[0],
                "why": "보기",
                "same": decide(block.split("학습 지시: ")[-1], index),
            }
            for index, block in enumerate(blocks)
        ]
        message = {"role": "assistant", "content": json.dumps(rows, ensure_ascii=False)}
        usage = {"prompt_tokens": 10, "completion_tokens": 5}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    return httpx.MockTransport(reply)


LLM = Connection(
    role="llm", base_url=LLM_URL, model="test-chat", provider="openai", api_key=LLM_KEY
)


async def test_judge_same_needs_the_same_answer_in_both_orders():
    # 준비: 내용으로 '같다'를 고르면 두 순서 모두 같고, 자리에 끌려 첫 쌍만 '같다'고 하면 엇갈린다
    pairs = [("판교점 일요일 영업?", "명동점 공휴일 영업?"), ("D1 상태?", "주문 D1 상태 알려 줘")]
    by_content = _same_llm(lambda train, _index: "yes" if "D1" in train else "no")
    by_position = _same_llm(lambda _train, index: "yes" if index == 0 else "no")

    # 실행
    content_answers, tokens, error = await contamination.judge_same(
        LLM, pairs, transport=by_content
    )
    position_answers, _, _ = await contamination.judge_same(LLM, pairs, transport=by_position)

    # 확인
    assert (content_answers, tokens, error) == (["no", "yes"], 30, None)
    assert position_answers == ["unsure", "unsure"]
