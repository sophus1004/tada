"""필드 맞춤 짐작: 원본의 열 이름을 보고 실행 기록인지 대조할 학습 데이터인지와 칸을 고른다.

시스템의 미리 보기는 열 이름과 앞쪽 줄까지만 준다. 그 열을 실행 · 판정으로 어떻게 맞출지는 이 모듈의 규칙이다.
메시지 목록 칸이 있으면 실행 기록, 없고 글 칸만 있으면 학습 데이터로 짐작한다(사람이 바꿀 수 있다).
"""

from tada.modules.evaluation.schemas import FieldMappingRead

# 칸마다 찾는 열 이름. 앞에 있는 이름일수록 먼저 고른다.
MESSAGES_NAMES = (
    "messages",
    "trajectory",
    "trace",
    "conversations",
    "conversation",
    "steps",
    "chat",
    "대화",
    "실행",
)
TOOLS_NAMES = ("tools", "functions", "tool_definitions", "도구")
TASK_NAMES = ("task", "instruction", "query", "question", "goal", "input", "과제", "질문")
TASK_KEY_NAMES = ("task_id", "task_key", "problem_id", "case_id", "과제 번호", "과제번호")
RUN_KEY_NAMES = ("run_id", "trace_id", "session_id", "episode_id", "id", "실행 번호", "실행번호")
OUTCOME_NAMES = (
    "outcome",
    "success",
    "label",
    "verdict",
    "result",
    "human_label",
    "판정",
    "정답",
    "성공",
)
FAILED_STEP_NAMES = ("failed_step", "fail_step", "error_step", "wrong_step", "틀린 단계")
FAILURE_NAMES = ("failure", "failure_type", "error_type", "fail_reason_type", "실패 유형")
RATER_NAMES = ("rater", "annotator", "labeler", "reviewer", "평가자")
REASON_NAMES = ("reason", "rationale", "comment", "note", "까닭", "이유")
JUDGE_SCORE_NAMES = ("judge_score", "judge", "llm_score", "auto_score", "score", "채점기 점수")
TEXT_NAMES = ("text", "prompt", "instruction", "question", "input", "글", "지시")


def suggest_mapping(columns: list[str]) -> FieldMappingRead:
    """열 이름으로 가져올 것과 칸을 짐작한다. 못 찾은 칸은 None."""
    messages = _find(columns, MESSAGES_NAMES)
    if messages is None:
        text = _find(columns, TEXT_NAMES)
        return _read("reference", text=text)
    used = {messages}
    tools = _find(columns, TOOLS_NAMES, skip=used)
    used.add(tools)
    task_key = _find(columns, TASK_KEY_NAMES, skip=used)
    used.add(task_key)
    run_key = _find(columns, RUN_KEY_NAMES, skip=used)
    used.add(run_key)
    task = _find(columns, TASK_NAMES, skip=used)
    used.add(task)
    failed_step = _find(columns, FAILED_STEP_NAMES, skip=used)
    used.add(failed_step)
    failure = _find(columns, FAILURE_NAMES, skip=used)
    used.add(failure)
    outcome = _find(columns, OUTCOME_NAMES, skip=used)
    used.add(outcome)
    rater = _find(columns, RATER_NAMES, skip=used)
    used.add(rater)
    reason = _find(columns, REASON_NAMES, skip=used)
    used.add(reason)
    judge_score = _find(columns, JUDGE_SCORE_NAMES, skip=used)
    return _read(
        "runs",
        messages=messages,
        tools=tools,
        task=task,
        task_key=task_key,
        run_key=run_key,
        outcome=outcome,
        failed_step=failed_step,
        failure=failure,
        rater=rater,
        reason=reason,
        judge_score=judge_score,
    )


def _read(kind: str, **columns: str | None) -> FieldMappingRead:
    names = (
        "messages",
        "tools",
        "task",
        "task_key",
        "run_key",
        "outcome",
        "failed_step",
        "failure",
        "rater",
        "reason",
        "judge_score",
        "text",
    )
    return FieldMappingRead(kind=kind, **{name: columns.get(name) for name in names})  # type: ignore[arg-type]


def _find(
    columns: list[str], wanted_names: tuple[str, ...], *, skip: set[str | None] | None = None
) -> str | None:
    """wanted_names 순서대로 찾아 처음 맞는 열 이름. 대소문자는 가리지 않고, skip의 열은 고르지 않는다."""
    skipped = skip or set()
    # 대소문자만 다른 열이 여럿이면 앞의 열이 남도록 뒤에서부터 채운다.
    by_lower_name = {
        column.strip().lower(): column for column in reversed(columns) if column not in skipped
    }
    for wanted in wanted_names:
        if wanted in by_lower_name:
            return by_lower_name[wanted]
    return None
