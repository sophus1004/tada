"""만든 실패(채점기 학습용) 테스트: 규칙으로 한 곳만 바꾼다(확인 빼기 · 인자 바꾸기 · 다른 도구), LLM으로 마지막 답을 바꾼다."""

import json

import httpx

from tada.modules.evaluation import failures
from tada.modules.evaluation.models import Question
from tada.system.models import Connection
from tests.modules.evaluation.helpers import TOOLS, cancel_run, llm_message, lookup_run
from tests.system.helpers import LLM_KEY, LLM_URL


def test_drop_confirmation_removes_question_before_irreversible_call():
    # 준비
    messages = cancel_run("D5 취소해 주세요", "D5", confirm=True)

    # 실행
    variant = failures.make_variant(messages, TOOLS, Question.CONFIRM)

    # 확인: 확인 질문 · 동의를 빼고 취소 호출이 바로 온다. 맞는 짝은 원래 실행의 확인 질문 자리다.
    assert variant is not None
    assert variant.failure == "confirm"
    assert variant.messages[-1]["tool_calls"][0]["function"]["name"] == "cancel_order"
    assert variant.step == len(variant.messages) - 1
    assert messages[variant.chosen_turn]["content"].endswith("되돌릴 수 없습니다.")
    assert variant.extra() == {"pair": {"prefix_len": 3, "chosen_turn": 3}}


def test_drop_confirmation_returns_none_without_confirmation():
    # 실행
    variant = failures.make_variant(
        cancel_run("D5 취소", "D5", confirm=False), TOOLS, Question.CONFIRM
    )

    # 확인
    assert variant is None


def test_change_argument_changes_last_digit_of_order_number():
    # 실행
    variant = failures.make_variant(
        lookup_run("D1 상태", "D1", "배송 중", "배송 중입니다."), TOOLS, Question.ARGS_GROUNDED
    )

    # 확인
    assert variant is not None
    call = variant.messages[-1]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"order_id": "D2"}
    assert variant.reason == "order_id: D1 → D2"


def test_swap_tool_uses_other_tool_with_same_arguments():
    # 실행
    variant = failures.make_variant(
        lookup_run("D1 상태", "D1", "배송 중", "배송 중입니다."), TOOLS, Question.RIGHT_TOOL
    )

    # 확인: 같은 인자(order_id)로 부를 수 있는 도구로 바꾼다(list_orders는 period가 있어야 해서 아니다)
    assert variant is not None
    assert variant.messages[-1]["tool_calls"][0]["function"]["name"] == "cancel_order"
    assert variant.reason == "get_order → cancel_order"


async def test_llm_variant_changes_last_answer_and_skips_same_reply():
    # 준비
    connection = Connection(
        role="llm", base_url=LLM_URL, model="test-chat", provider="openai", api_key=LLM_KEY
    )
    messages = lookup_run("D1 상태", "D1", "배송 중", "D1은 배송 중입니다.")
    changed = httpx.MockTransport(lambda request: llm_message("D1은 배송 완료입니다."))
    same = httpx.MockTransport(lambda request: llm_message("D1은  배송 중입니다."))

    # 실행
    variant, used = await failures.make_llm_variant(
        connection, messages, Question.READ_RESULT, transport=changed
    )
    unchanged, _ = await failures.make_llm_variant(
        connection, messages, Question.READ_RESULT, transport=same
    )

    # 확인
    assert variant is not None
    assert variant.messages[-1]["content"] == "D1은 배송 완료입니다."
    assert (variant.step, variant.failure, used) == (3, "read_result", 120)
    assert unchanged is None
