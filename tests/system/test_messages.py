"""메시지 읽기 · 대화 구조 · 도구 호출 형식 테스트 (생성 · 평가 모듈이 함께 쓴다)."""

import json

from tada.system import messages

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["order_id"],
            },
        },
    }
]


def _call(call_id: str, name: str, arguments: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_parse_messages_reads_sharegpt_function_calls_and_links_results():
    # 준비
    raw = json.dumps(
        [
            {"from": "human", "value": "주문 D1?"},
            {
                "from": "function_call",
                "value": json.dumps({"name": "get_order", "arguments": {"order_id": "D1"}}),
            },
            {"from": "observation", "value": "배송 중"},
            {"from": "gpt", "value": "배송 중입니다."},
        ],
        ensure_ascii=False,
    )

    # 실행
    parsed = messages.parse_messages(raw)

    # 확인
    assert [m["role"] for m in parsed] == ["user", "assistant", "tool", "assistant"]
    assert parsed[1]["tool_calls"][0]["id"] == "call_1"
    assert parsed[2]["tool_call_id"] == "call_1"


def test_parse_messages_returns_reason_for_bad_values():
    # 실행 · 확인
    assert messages.parse_messages("") == []
    assert messages.parse_messages('{"role": "user"}') == messages.SKIP_NOT_LIST
    assert (
        messages.parse_messages([{"role": "robot", "content": "x"}]) == messages.SKIP_UNKNOWN_ROLE
    )
    assert messages.parse_tools('{"name": "x"}') == messages.SKIP_BAD_TOOLS
    assert messages.parse_tools("") is None


def test_is_well_formed_accepts_tool_turns_and_rejects_tool_without_call():
    # 준비
    good = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c1", "get_order", "{}")]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"},
        {"role": "assistant", "content": "a"},
    ]
    bad = [{"role": "user", "content": "q"}, {"role": "tool", "content": "r"}]

    # 실행 · 확인
    assert messages.is_well_formed(good)
    assert not messages.is_well_formed(bad)


def test_tool_problems_find_broken_json_unknown_tool_missing_arg_and_type():
    # 준비
    cases = {
        "인자 JSON 깨짐": _call("c1", "get_order", '{"order_id": "D1"'),
        "정의에 없는 도구": _call("c1", "cancel", '{"order_id": "D1"}'),
        "인자 빠짐": _call("c1", "get_order", "{}"),
        "인자 형": _call("c1", "get_order", '{"order_id": "D1", "count": true}'),
    }

    # 실행 · 확인
    for expected, call in cases.items():
        assert messages.tool_problem_text(call, TOOLS) == expected
    assert messages.tool_problem_text(_call("c1", "get_order", '{"order_id": "D1"}'), TOOLS) is None


def test_tool_problems_mark_orphan_result_and_unanswered_call_once():
    # 준비: 결과가 없는 호출(1번) · 가리키는 호출이 없는 결과(3번), 깨진 호출의 결과는 한 번만 센다
    conversation = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "get_order", '{"order_id": "D1"}')],
        },
        {"role": "assistant", "content": "", "tool_calls": [_call("c2", "get_order", "{bad")]},
        {"role": "tool", "tool_call_id": "c2", "content": "r"},
        {"role": "tool", "tool_call_id": "zz", "content": "r"},
        {"role": "assistant", "content": "a"},
    ]

    # 실행
    found = messages.tool_problems(conversation, TOOLS)

    # 확인
    assert found == [1, 2, 4]
