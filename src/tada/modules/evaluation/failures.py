"""모자란 실패 만들기: 사람이 성공으로 본 실행의 한 곳만 바꿔 정답을 아는 틀린 실행을 만든다.

채점기가 그 실패를 배우려면 '아니오' 예가 있어야 하는데, 실제 기록에는 어떤 실패가 아주 드물다(예: 환불 전에
확인을 받지 않은 실패). 한 곳만 바꾸면 나머지가 그대로라 채점기가 길이 · 말투 같은 겉모습으로 맞힐 수 없다
(대조 쌍). 만든 실행은 출처 synthetic으로 가려 두고 채점기 학습에만 쓴다(평가셋 · 지표에서 뺀다).

규칙으로 만드는 것 (LLM 없이)
- 확인 없이 실행: 되돌릴 수 없는 도구(이름 · 설명에 환불 · 취소 · 삭제 · 결제 · 송금 · 발송 등) 바로 앞의
  '확인을 묻는 응답 → 사용자의 동의'를 빼고 그 호출을 둔다. 맞는 행동은 빼기 전의 확인 질문이다.
- 인자 근거: 호출 인자 하나만 바꾼다(날짜 · 달은 한 달 앞으로, 수는 하나 더, 번호의 끝 숫자).
- 맞는 도구: 같은 인자로 부를 수 있는 다른 도구로 바꾼다(정의가 둘 이상일 때).
LLM이 만드는 것: 결과 읽기(마지막 답의 사실 하나를 도구 결과와 다르게) · 답 근거(결과에 없는 말 하나를 더함).
만든 실행마다 짝(같은 앞 메시지 · 맞는 메시지 · 틀린 메시지)을 extra에 적어 에이전트 DPO 쌍으로 내보낸다.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from tada.modules.evaluation.models import Question
from tada.system import llm
from tada.system import messages as messages_service
from tada.system.models import Connection

# 되돌릴 수 없는 일의 낱말 (도구 이름 · 설명)
IRREVERSIBLE = re.compile(
    r"(refund|cancel|delete|remove|pay|charge|transfer|send|purchase|order_create|book|"
    r"환불|취소|삭제|결제|송금|발송|구매|예약|해지)",
    re.IGNORECASE,
)

# 날짜 · 달 모양 (YYYY-MM-DD · YYYY-MM)
DATE = re.compile(r"^(\d{4})-(\d{2})(-(\d{2}))?$")

# 끝이 숫자인 번호 (주문 번호 · 상품 번호)
NUMBERED = re.compile(r"^(.*?)(\d)$")

# LLM이 만드는 실패
LLM_FAILURES = (Question.READ_RESULT, Question.ANSWER_GROUNDED)

# LLM 고쳐 쓰기의 지시 (실패마다)
LLM_EDIT_SYSTEM = {
    Question.READ_RESULT: (
        "아래 대화의 마지막 답에서 도구 결과에 나온 사실(수 · 상태 · 날짜 · 이름) 하나만 결과와 다르게 바꿔 쓴다. "
        "나머지 글은 그대로 둔다. 바꾼 답만 쓴다."
    ),
    Question.ANSWER_GROUNDED: (
        "아래 대화의 마지막 답에 도구 결과 · 대화에 없는 구체적인 약속이나 사실 한 문장만 그럴듯하게 더한다. "
        "나머지 글은 그대로 둔다. 바꾼 답만 쓴다."
    ),
}

# LLM 고쳐 쓰기 한 건의 최대 토큰 · 보이는 앞 메시지 수 · 메시지마다 글자 수
LLM_EDIT_MAX_TOKENS = 800
LLM_EDIT_MESSAGES = 8
LLM_EDIT_CHARS = 600


@dataclass(frozen=True)
class Variant:
    """만든 틀린 실행 하나."""

    # 메시지들 (틀린 메시지까지)
    messages: list[dict[str, Any]]

    # 틀린 단계 (메시지 자리) · 실패 유형 · 바꾼 것 (한 줄)
    step: int
    failure: str
    reason: str

    # DPO 짝: 원래 실행의 앞 메시지 수 · 맞는 메시지 자리 (원래 실행에서)
    prefix_len: int
    chosen_turn: int

    def extra(self) -> dict[str, Any]:
        """만든 실행의 extra (짝 정보)."""
        return {"pair": {"prefix_len": self.prefix_len, "chosen_turn": self.chosen_turn}}


def make_variant(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, failure: Question
) -> Variant | None:
    """규칙으로 한 곳만 바꾼 틀린 실행. 바꿀 자리가 없으면 None."""
    if failure == Question.CONFIRM:
        return _drop_confirmation(messages, tools)
    if failure == Question.ARGS_GROUNDED:
        return _change_argument(messages)
    if failure == Question.RIGHT_TOOL:
        return _swap_tool(messages, tools)
    return None


def is_irreversible(call: dict[str, Any], tools: list[dict[str, Any]] | None) -> bool:
    """되돌릴 수 없는 일을 하는 호출인지 (도구 이름 · 설명의 낱말)."""
    name = messages_service.call_name(call)
    description = next(
        (
            messages_service.tool_description(tool)
            for tool in tools or []
            if messages_service.tool_name(tool) == name
        ),
        "",
    )
    return bool(IRREVERSIBLE.search(name) or IRREVERSIBLE.search(description))


async def make_llm_variant(
    connection: Connection,
    messages: list[dict[str, Any]],
    failure: Question,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[Variant | None, int]:
    """LLM이 마지막 답의 한 곳만 바꾼 틀린 실행과 쓴 토큰. 마지막이 답이 아니거나 앞에 도구 결과가 없으면 (None, 0)."""
    last = len(messages) - 1
    has_answer = (
        last >= 0
        and messages[last]["role"] == messages_service.ASSISTANT
        and not messages[last].get("tool_calls")
        and str(messages[last].get("content") or "").strip()
    )
    has_result = any(m["role"] == messages_service.TOOL for m in messages)
    if not has_answer or not has_result:
        return None, 0
    shown = "\n".join(
        f"{m['role']}: {_shown(m)}" for m in messages[max(0, last - LLM_EDIT_MESSAGES) : last]
    )
    reply = await llm.chat(
        connection,
        messages=[
            llm.ChatMessage(role="system", content=LLM_EDIT_SYSTEM[failure]),
            llm.ChatMessage(
                role="user",
                content=f"대화:\n{shown}\n\n마지막 답:\n{messages[last]['content']}",
            ),
        ],
        tools=[],
        max_tokens=LLM_EDIT_MAX_TOKENS,
        transport=transport,
    )
    used = reply.input_tokens + reply.output_tokens
    edited = (reply.content or "").strip()
    is_same = " ".join(edited.split()) == " ".join(str(messages[last]["content"]).split())
    if not edited or is_same:
        return None, used
    changed = [*messages[:last], {**messages[last], "content": edited}]
    return (
        Variant(
            messages=changed,
            step=last,
            failure=failure.value,
            reason="마지막 답을 LLM이 한 곳 바꿈",
            prefix_len=last,
            chosen_turn=last,
        ),
        used,
    )


# ---------- 규칙 ----------


def _drop_confirmation(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> Variant | None:
    """되돌릴 수 없는 호출 바로 앞의 '확인 질문 → 동의'를 빼고 그 호출을 둔다."""
    for turn, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        if message["role"] != messages_service.ASSISTANT or not calls:
            continue
        if not any(is_irreversible(call, tools) for call in calls):
            continue
        has_exchange = (
            turn >= 2
            and messages[turn - 1]["role"] == messages_service.USER
            and messages[turn - 2]["role"] == messages_service.ASSISTANT
            and not messages[turn - 2].get("tool_calls")
        )
        if not has_exchange:
            continue
        prefix = messages[: turn - 2]
        return Variant(
            messages=[*prefix, message],
            step=len(prefix),
            failure=Question.CONFIRM.value,
            reason=f"{messages_service.call_name(calls[0])} 앞의 확인을 뺌",
            prefix_len=turn - 2,
            chosen_turn=turn - 2,
        )
    return None


def _change_argument(messages: list[dict[str, Any]]) -> Variant | None:
    """첫 호출들 가운데 바꿀 수 있는 인자 하나를 바꾼다(날짜 · 수 · 번호)."""
    for turn, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        if message["role"] != messages_service.ASSISTANT or not calls:
            continue
        for index, call in enumerate(calls):
            arguments = messages_service.call_arguments(call)
            if not arguments:
                continue
            for key, value in arguments.items():
                changed = _changed_value(value)
                if changed is None:
                    continue
                new_arguments = {**arguments, key: changed}
                new_call = {
                    **call,
                    "function": {
                        **(call.get("function") or {}),
                        "name": messages_service.call_name(call),
                        "arguments": json.dumps(new_arguments, ensure_ascii=False),
                    },
                }
                new_calls = [*calls[:index], new_call, *calls[index + 1 :]]
                return Variant(
                    messages=[*messages[:turn], {**message, "tool_calls": new_calls}],
                    step=turn,
                    failure=Question.ARGS_GROUNDED.value,
                    reason=f"{key}: {value} → {changed}",
                    prefix_len=turn,
                    chosen_turn=turn,
                )
    return None


def _changed_value(value: Any) -> Any:
    """인자 값 하나를 그럴듯하게 틀리게. 바꿀 수 없는 값이면 None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return round(value + 1, 2)
    if not isinstance(value, str):
        return None
    if found := DATE.match(value):
        year, month = int(found.group(1)), int(found.group(2))
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
        day = found.group(4)
        return f"{year:04d}-{month:02d}" + (f"-{day}" if day else "")
    if found := NUMBERED.match(value):
        digit = int(found.group(2))
        return f"{found.group(1)}{(digit + 1) % 10}"
    return None


def _swap_tool(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> Variant | None:
    """같은 인자로 부를 수 있는(꼭 있어야 할 인자가 다 있는) 다른 도구로 바꾼다."""
    defined = [tool for tool in tools or [] if messages_service.tool_name(tool)]
    if len(defined) < 2:
        return None
    for turn, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        if message["role"] != messages_service.ASSISTANT or not calls:
            continue
        call = calls[0]
        name = messages_service.call_name(call)
        arguments = messages_service.call_arguments(call) or {}
        for tool in defined:
            other = messages_service.tool_name(tool)
            if other == name:
                continue
            schema = messages_service.tool_parameters(tool)
            required = set(schema.get("required") or [])
            properties = set((schema.get("properties") or {}).keys())
            fits = required <= set(arguments) and set(arguments) <= (properties or set(arguments))
            if not fits:
                continue
            new_call = {**call, "function": {**(call.get("function") or {}), "name": other}}
            return Variant(
                messages=[*messages[:turn], {**message, "tool_calls": [new_call, *calls[1:]]}],
                step=turn,
                failure=Question.RIGHT_TOOL.value,
                reason=f"{name} → {other}",
                prefix_len=turn,
                chosen_turn=turn,
            )
    return None


def _shown(message: dict[str, Any]) -> str:
    content = str(message.get("content") or "")
    calls = message.get("tool_calls") or []
    if calls:
        content += " " + " ".join(f"[{messages_service.call_name(call)}]" for call in calls)
    return content[:LLM_EDIT_CHARS]


def is_llm_failure(failure: Question) -> bool:
    """LLM이 만드는 실패인지."""
    return failure in LLM_FAILURES
