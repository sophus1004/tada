"""대화 메시지 읽기와 모양 검사(모든 모듈): 여러 원본 모양의 대화 목록을 같은 모양으로 맞추고, 역할 순서와
도구 호출 형식이 맞는지 본다.

같은 모양 = [{"role": system · user · assistant · tool, "content": 글}]. 도구 호출은 응답 메시지의
"tool_calls" [{"id", "type": "function", "function": {"name", "arguments"}}], 도구 결과는 tool 역할 메시지의
"tool_call_id"로 잇는다(OpenAI 모양). ShareGPT · LLaMA-Factory의 function_call · observation과 옛 OpenAI의
function_call도 이 모양으로 맞춘다.

LLM 대화 데이터(생성)와 에이전트 실행 기록(평가)이 같이 쓴다. 메시지를 어떤 단위(지시 · 응답 · 실행)로 넣을지는 모듈이 정한다.
DB를 모르는 계산만 둔다.
"""

import json
from typing import Any

from tada.system import tables

# 역할 이름
SYSTEM = "system"
USER = "user"
ASSISTANT = "assistant"
TOOL = "tool"

# 원본의 역할 이름 → 역할 (TRL · ShareGPT · LLaMA-Factory · Gemini가 쓰는 이름들)
ROLE_ALIASES = {
    "system": SYSTEM,
    "user": USER,
    "human": USER,
    "prompter": USER,
    "assistant": ASSISTANT,
    "gpt": ASSISTANT,
    "bot": ASSISTANT,
    "model": ASSISTANT,
    "chatgpt": ASSISTANT,
}

# 도구 결과의 역할 이름 (OpenAI tool · 옛 function · LLaMA-Factory observation · Llama ipython)
TOOL_RESULT_ROLES = {"tool", "function", "observation", "ipython"}

# 도구 호출을 따로 된 메시지로 두는 역할 이름 (ShareGPT · LLaMA-Factory). 응답의 tool_calls로 맞춘다.
TOOL_CALL_ROLES = {"function_call", "tool_call"}

# 대화 목록을 읽을 수 없는 이유 (모듈이 '건너뛴 줄'의 이유로 그대로 쓴다)
SKIP_NOT_LIST = "대화 목록이 아님"
SKIP_UNKNOWN_ROLE = "알 수 없는 역할"
SKIP_BAD_TOOLS = "도구 정의를 읽을 수 없음"

# 도구 호출 번호를 원본이 주지 않았을 때(ShareGPT) 붙이는 앞머리
CALL_ID_PREFIX = "call_"

# 도구 인자의 JSON Schema 기본 형 → 파이썬 형 (스키마 검사는 필요한 만큼만: 꼭 있어야 할 칸 · 모르는 칸 · 기본 형)
SCHEMA_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


# ---------- 읽기 ----------


def parse_messages(value: Any) -> list[dict[str, Any]] | str:
    """대화 목록 칸(JSON 글이나 목록)을 같은 모양의 메시지들로 읽는다. role/content · from/value 둘 다,
    도구 호출 · 결과도 받는다. 비었으면 빈 목록, 읽을 수 없으면 이유(SKIP_*)."""
    items = json_value(value)
    if items is None:
        return []
    if not isinstance(items, list):
        return SKIP_NOT_LIST
    messages: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return SKIP_NOT_LIST
        message = parse_message(item, messages)
        if isinstance(message, str):
            return message
        messages.append(message)
    return messages


def parse_message(item: dict[str, Any], before: list[dict[str, Any]]) -> dict[str, Any] | str:
    """메시지 하나. 도구 호출은 응답의 tool_calls로, 도구 결과는 tool 역할로 맞춘다. 모르는 역할이면 이유."""
    raw_role = str(item.get("role", item.get("from", ""))).strip().lower()
    content = content_text(item.get("content", item.get("value")))
    if raw_role in TOOL_CALL_ROLES:
        # ShareGPT의 function_call: 값이 {"name", "arguments"} JSON 글이다.
        call = json_value(item.get("value", item.get("content")))
        calls = call if isinstance(call, list) else [call]
        return {
            "role": ASSISTANT,
            "content": "",
            "tool_calls": [tool_call(entry, before) for entry in calls if isinstance(entry, dict)],
        }
    if raw_role in TOOL_RESULT_ROLES:
        message: dict[str, Any] = {"role": TOOL, "content": content}
        call_id = item.get("tool_call_id") or last_call_id(before)
        if call_id is not None:
            message["tool_call_id"] = str(call_id)
        if item.get("name"):
            message["name"] = str(item["name"])
        return message
    role = ROLE_ALIASES.get(raw_role)
    if role is None:
        return SKIP_UNKNOWN_ROLE
    message = {"role": role, "content": content}
    raw_calls = item.get("tool_calls") or (
        [{"function": item["function_call"]}] if item.get("function_call") else None
    )
    if role == ASSISTANT and raw_calls:
        message["tool_calls"] = [tool_call(entry, before) for entry in raw_calls]
    return message


def tool_call(entry: dict[str, Any], before: list[dict[str, Any]]) -> dict[str, Any]:
    """도구 호출 하나를 {"id", "type": "function", "function": {"name", "arguments"}}로. 번호가 없으면 붙인다."""
    function = entry.get("function") if isinstance(entry.get("function"), dict) else entry
    count = sum(len(m.get("tool_calls") or []) for m in before)
    return {
        "id": str(entry.get("id") or f"{CALL_ID_PREFIX}{count + 1}"),
        "type": "function",
        "function": {
            "name": str(function.get("name") or ""),
            "arguments": function.get("arguments", function.get("parameters", {})),
        },
    }


def last_call_id(before: list[dict[str, Any]]) -> str | None:
    """앞 메시지들 가운데 마지막 도구 호출의 번호 (결과가 번호를 주지 않을 때 잇는다)."""
    for message in reversed(before):
        calls = message.get("tool_calls") or []
        if calls:
            answered = {m.get("tool_call_id") for m in before if m["role"] == TOOL}
            for call in calls:
                if call["id"] not in answered:
                    return str(call["id"])
            return str(calls[-1]["id"])
    return None


def json_value(value: Any) -> Any:
    """칸 값이 JSON 글이면 읽은 값, 이미 목록 · 사전이면 그대로. 비었거나 읽을 수 없으면 None(글이면 그 글)."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def content_text(content: Any) -> str:
    """메시지 글. 여러 조각([{"type": "text", "text": …}])이면 글 조각만 이어 붙인다."""
    if content is None:
        return ""
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        return "\n".join(part for part in parts if part).replace(tables.NUL, "")
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content).replace(tables.NUL, "")


def parse_tools(value: Any) -> list[dict[str, Any]] | None | str:
    """도구 정의 칸. 비었으면 None, 정의 목록이 아니면 이유 '도구 정의를 읽을 수 없음'."""
    if value is None or value == "":
        return None
    tools = json_value(value)
    if not isinstance(tools, list) or not all(isinstance(tool, dict) for tool in tools):
        return SKIP_BAD_TOOLS
    return tools or None


# ---------- 대화 구조 ----------


def is_well_formed(messages: list[dict[str, Any]]) -> bool:
    """역할 순서가 맞는지: system은 맨 앞에 하나만, 그 뒤는 user로 시작해 user · assistant가 번갈아 끝은 assistant.

    응답이 없는 대화(지시만)는 끝이 user여도 된다. 도구 대화는 tool_calls가 있는 assistant 뒤에 tool 결과가
    하나 이상 오고 다시 assistant가 이어진다(tool은 그 자리에만 온다).
    """
    body = messages[1:] if messages and messages[0]["role"] == SYSTEM else messages
    if not body or body[0]["role"] != USER:
        return False
    previous = None
    for message in body:
        role = message["role"]
        if role == TOOL:
            # tool은 도구를 부른 응답이나 다른 tool 결과 뒤에만 온다.
            after_call = previous is not None and (
                previous["role"] == TOOL
                or (previous["role"] == ASSISTANT and previous.get("tool_calls"))
            )
            if not after_call:
                return False
        elif role == USER:
            if previous is not None and previous["role"] == USER:
                return False
            if (
                previous is not None
                and previous["role"] == ASSISTANT
                and previous.get("tool_calls")
            ):
                return False
        elif role == ASSISTANT:
            if previous is not None and previous["role"] == ASSISTANT:
                return False
            if previous is not None and previous["role"] == SYSTEM:
                return False
        else:
            return False
        previous = message
    return body[-1]["role"] in (ASSISTANT, USER, TOOL)


# ---------- 도구 호출 형식 ----------


def tool_problems(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[int]:
    """도구 호출이 잘못된 메시지 자리들(차례대로, 겹치지 않게). 도구 대화가 아니면 빈 목록.

    인자 JSON이 깨짐 · 정의에 없는 도구(정의가 있을 때) · 꼭 있어야 할 인자가 없거나 형이 다름 ·
    결과(tool)가 가리키는 호출이 없음 · 마지막 응답이 아닌데 결과가 없는 호출을 잡는다.
    """
    defined = _defined(tools)
    bad: list[int] = []
    open_calls: dict[str, int] = {}
    last = len(messages) - 1
    for turn, message in enumerate(messages):
        if message["role"] == ASSISTANT:
            for call in message.get("tool_calls") or []:
                if call_problem(call, defined):
                    bad.append(turn)
                # 틀린 호출도 번호를 적어 둔다(그 결과를 '가리키는 호출 없음'으로 한 번 더 세지 않게).
                if call.get("id") and turn != last:
                    open_calls[str(call["id"])] = turn
        elif message["role"] == TOOL:
            call_id = message.get("tool_call_id")
            if call_id is not None and str(call_id) in open_calls:
                open_calls.pop(str(call_id))
            elif call_id is not None:
                bad.append(turn)
    bad.extend(open_calls.values())
    return sorted(set(bad))


def tool_problem_text(call: dict[str, Any], tools: list[dict[str, Any]] | None) -> str | None:
    """호출 하나의 문제를 낱말로 (검토 · 패널에 보인다). 문제가 없으면 None."""
    return call_problem(call, _defined(tools))


def call_arguments(call: dict[str, Any]) -> dict[str, Any] | None:
    """호출의 인자(사전). JSON 글이면 읽는다. 읽을 수 없거나 사전이 아니면 None."""
    function = call.get("function") or call
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None
    return arguments if isinstance(arguments, dict) else None


def call_name(call: dict[str, Any]) -> str:
    """호출한 도구 이름."""
    function = call.get("function") or call
    return str(function.get("name") or "")


def tool_name(tool: dict[str, Any]) -> str:
    """도구 정의의 이름 ({"type": "function", "function": {...}} · {"name": …} 둘 다)."""
    body = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    return str(body.get("name") or "")


def tool_parameters(tool: dict[str, Any]) -> dict[str, Any]:
    """도구 정의의 인자 스키마. 없으면 빈 사전."""
    body = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    parameters = body.get("parameters")
    return parameters if isinstance(parameters, dict) else {}


def tool_description(tool: dict[str, Any]) -> str:
    """도구 정의의 설명. 없으면 빈 글."""
    body = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    return str(body.get("description") or "")


def call_problem(call: dict[str, Any], defined: dict[str, dict[str, Any]]) -> str | None:
    """호출 하나의 문제 낱말: 인자 JSON 깨짐 · 정의에 없는 도구 · 인자 빠짐 · 모르는 인자 · 인자 형."""
    name = call_name(call)
    arguments = call_arguments(call)
    if arguments is None:
        return "인자 JSON 깨짐"
    if not defined:
        return None
    if name not in defined:
        return "정의에 없는 도구"
    schema = tool_parameters(defined[name])
    properties = schema.get("properties") or {}
    for required in schema.get("required") or []:
        if required not in arguments:
            return "인자 빠짐"
    for key, value in arguments.items():
        if key not in properties:
            if schema.get("additionalProperties") is False:
                return "모르는 인자"
            continue
        expected = SCHEMA_TYPES.get(str(properties[key].get("type", "")))
        is_bool_as_number = isinstance(value, bool) and bool not in (expected or ())
        if expected and (not isinstance(value, expected) or is_bool_as_number):
            return "인자 형"
    return None


def _defined(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    return {tool_name(tool): tool for tool in tools or [] if tool_name(tool)}
