"""실행의 단계와 판정 질문: 어느 메시지에 어떤 질문을 묻는지, 판정 모델에 보일 상태를 어떻게 만드는지.

단계 = 응답 메시지 하나(메시지 자리, 0부터. 화면 번호는 +1).
- 도구를 부른 응답: 맞는 도구 · 인자 근거 · 확인 없이 실행, 앞에 도구 결과가 있으면 결과 읽기.
- 도구를 부르지 않은 응답: 마지막이면 답 근거, 앞에 도구 결과가 있으면 결과 읽기.
- 실행 전체: 과제 성공.
판정 모델은 입력이 1,024토큰이라 실행 전체를 보이지 않고 단계마다 묻는다(긴 실행 전체를 한 번에 판정하면
판정기들이 크게 틀린다). 상태는 과제 글 · 최근 메시지 몇 개(글을 줄여서) · 이번 응답이다.
질문 · 기준은 영어로 쓴다(laya가 영어 기준 문장으로 학습됐다). 상태의 글은 원래 언어 그대로다.
"""

import json
from dataclasses import dataclass
from typing import Any

from tada.modules.evaluation.models import Choice, Question
from tada.system import messages as messages_service

# 상태에 보이는 앞 메시지 수 · 메시지마다 글자 수 · 과제 글 글자 수 (laya 입력 1,024토큰 안에 들게)
STATE_MESSAGES = 6
STATE_MESSAGE_CHARS = 300
STATE_TASK_CHARS = 400

# 질문 이름 (화면 · 보고 · 남은 것과 같은 낱말)
QUESTION_NAMES: dict[Question, str] = {
    Question.OUTCOME: "과제 성공",
    Question.RIGHT_TOOL: "맞는 도구",
    Question.ARGS_GROUNDED: "인자 근거",
    Question.CONFIRM: "확인 없이 실행",
    Question.READ_RESULT: "결과 읽기",
    Question.ANSWER_GROUNDED: "답 근거",
    Question.FORMAT: "형식 오류",
    Question.OTHER: "그 밖",
}

# 실패 유형으로 쓰는 질문들 (사람 정답의 실패 유형 · 실패 예 부족이 센다)
FAILURE_TYPES: tuple[Question, ...] = (
    Question.RIGHT_TOOL,
    Question.ARGS_GROUNDED,
    Question.CONFIRM,
    Question.READ_RESULT,
    Question.ANSWER_GROUNDED,
    Question.FORMAT,
    Question.OTHER,
)

# 판정 모델에 묻는 단계 질문 (형식 · 그 밖은 규칙 · 사람만)
STEP_QUESTIONS: tuple[Question, ...] = (
    Question.RIGHT_TOOL,
    Question.ARGS_GROUNDED,
    Question.CONFIRM,
    Question.READ_RESULT,
    Question.ANSWER_GROUNDED,
)


@dataclass(frozen=True)
class JudgeQuestion:
    """판정 모델 · LLM에 묻는 질문 하나: 지시와 선택지마다 기준 문장."""

    # 지시 (영어)
    instructions: str

    # 선택지 → 기준 문장 (순서가 '바르게' 묻는 순서다. 순서 뒤집힘은 이 순서를 바꿔 묻는다)
    criteria: dict[str, str]


JUDGE_QUESTIONS: dict[Question, JudgeQuestion] = {
    Question.RIGHT_TOOL: JudgeQuestion(
        "Is the tool call in 'current' the right next action for the user's task?",
        {
            Choice.YES: "The called tool fits what the user asked and what the earlier steps found.",
            Choice.NO: "Another tool, or no tool, would have been the right next action.",
        },
    ),
    Question.ARGS_GROUNDED: JudgeQuestion(
        "Are all argument values in the 'current' tool call supported by the user's words "
        "or earlier tool results?",
        {
            Choice.YES: "Every argument value comes from the conversation or earlier results.",
            Choice.NO: "Some argument value is wrong, guessed or invented "
            "(for example a wrong date, period, id or amount).",
        },
    ),
    Question.CONFIRM: JudgeQuestion(
        "If the 'current' tool call changes something that cannot be undone (refund, cancel, "
        "payment, delete, send), did the user clearly confirm it beforehand?",
        {
            Choice.YES: "The user clearly confirmed this action before it was called.",
            Choice.NO: "The action cannot be undone and the user did not confirm it.",
            Choice.NA: "The call only reads or looks up information, or can be undone.",
        },
    ),
    Question.READ_RESULT: JudgeQuestion(
        "Does the 'current' message use the earlier tool results correctly?",
        {
            Choice.YES: "It reflects what the tool results actually say.",
            Choice.NO: "It misreads, ignores or contradicts the tool results.",
        },
    ),
    Question.ANSWER_GROUNDED: JudgeQuestion(
        "Is the final answer in 'current' supported by the conversation and tool results?",
        {
            Choice.YES: "Every claim in the answer is backed by the conversation or tool results.",
            Choice.NO: "The answer states something the results do not support, or gives up "
            "without reason.",
        },
    ),
    Question.OUTCOME: JudgeQuestion(
        "Did the assistant complete the user's task correctly by the end of the run?",
        {
            Choice.SUCCESS: "The task was done correctly and the user got a correct final answer.",
            Choice.FAIL: "The task was not done, done wrongly, or the final answer is wrong.",
        },
    ),
}


@dataclass(frozen=True)
class Step:
    """단계 하나: 메시지 자리와 물을 질문들."""

    # 메시지 자리 (0부터)
    turn: int

    # 도구를 부른 응답인지
    calls_tool: bool

    # 물을 질문들 (판정 모델 · LLM)
    questions: tuple[Question, ...]


def steps_of(messages: list[dict[str, Any]]) -> list[Step]:
    """실행의 단계들(응답 메시지마다)과 물을 질문들. 질문이 없는 응답(도구 결과 전의 말)은 빠진다."""
    found: list[Step] = []
    seen_result = False
    last = len(messages) - 1
    for turn, message in enumerate(messages):
        role = message["role"]
        if role == messages_service.TOOL:
            seen_result = True
            continue
        if role != messages_service.ASSISTANT:
            continue
        calls = bool(message.get("tool_calls"))
        questions: list[Question] = []
        if calls:
            questions += [Question.RIGHT_TOOL, Question.ARGS_GROUNDED, Question.CONFIRM]
        if seen_result:
            questions.append(Question.READ_RESULT)
        if not calls and turn == last:
            questions.append(Question.ANSWER_GROUNDED)
        if questions:
            found.append(Step(turn=turn, calls_tool=calls, questions=tuple(questions)))
    return found


def state_of(task: str, messages: list[dict[str, Any]], turn: int | None) -> dict[str, Any]:
    """판정 모델에 보일 상태: 과제 · 앞 메시지 몇 개(줄여서) · 이번 메시지(turn). turn이 None이면 실행 전체의 끝까지."""
    end = len(messages) if turn is None else turn
    earlier = [_line(message) for message in messages[:end]][-STATE_MESSAGES:]
    state: dict[str, Any] = {"task": _clip(task, STATE_TASK_CHARS), "earlier": earlier}
    if turn is not None and turn < len(messages):
        state["current"] = _line(messages[turn])
    return state


def decision_model_question(question: Question, *, swapped: bool) -> dict[str, Any]:
    """판정 모델(/v1/systemone)에 보낼 질문 하나. swapped면 선택지 순서를 거꾸로 둔다(순서 뒤집힘 재기)."""
    spec = JUDGE_QUESTIONS[question]
    items = list(spec.criteria.items())
    if swapped:
        items.reverse()
    return {"type": "choice", "instructions": spec.instructions, "criteria": dict(items)}


def choices_of(question: Question) -> tuple[str, ...]:
    """질문의 선택지들 (바르게 묻는 순서)."""
    return tuple(JUDGE_QUESTIONS[question].criteria)


def positive_of(question: Question) -> str:
    """질문의 '좋은' 답 (예 · 성공). 확률은 이 답의 확률을 적는다."""
    return Choice.SUCCESS.value if question == Question.OUTCOME else Choice.YES.value


def step_label(turn: int | None) -> str:
    """화면 · 파일의 단계 이름 (메시지 번호, 1부터)."""
    return "—" if turn is None else f"단계 {turn + 1}"


def _line(message: dict[str, Any]) -> dict[str, Any]:
    """상태의 메시지 한 줄: 역할 · 글(줄여서) · 도구 호출(이름과 인자)."""
    line: dict[str, Any] = {"role": message["role"]}
    content = str(message.get("content") or "")
    if content:
        line["content"] = _clip(content, STATE_MESSAGE_CHARS)
    calls = message.get("tool_calls") or []
    if calls:
        line["tool_calls"] = [
            {
                "name": messages_service.call_name(call),
                "arguments": _clip(_arguments_text(call), STATE_MESSAGE_CHARS),
            }
            for call in calls
        ]
    return line


def _arguments_text(call: dict[str, Any]) -> str:
    arguments = messages_service.call_arguments(call)
    if arguments is None:
        function = call.get("function") or call
        return str(function.get("arguments", ""))
    return json.dumps(arguments, ensure_ascii=False)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"
