"""평가 모듈의 내장 예시 만들기 (개발용, build.py가 부른다).

- agent: 가상 쇼핑몰 '달라마켓' 상담 에이전트의 실행 기록(원고 content/eval_agent/tasks.jsonl의 과제 38개).
  과제마다 맞는 실행과 한 곳이 틀린 실행(인자 · 도구 · 확인 없이 실행 · 결과 읽기 · 근거 없는 말 · 형식)을 만들고,
  평가자 1의 정답 · 일부 실행에 평가자 2의 정답 · 사용자 채점기 점수를 붙인다. 심은 문제: 같은 과제 · 도구 호출 형식 ·
  판정 전 실행 · 평가자 갈림 · 실패 유형 쏠림 · 너무 쉬운 과제 · 학습 데이터와 겹친 과제(대조할 학습 데이터 파일),
  분석 · LLM이 있어야 보이는 것(근접 중복 과제 · 바꿔 쓴 겹침 · 사람 판정 오류 · 가져온 점수의 긴 답 편향)은 semantic에.
- search: 사내 규정 검색 에이전트의 실행 기록(원고 content/eval_search). 문제를 심지 않은 대조군.
정답지의 checks는 진단과 같은 규칙으로 센 수다(테스트가 견준다).
"""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from tada.modules.evaluation import rules as evaluation_rules

ROOT = Path(__file__).resolve().parents[2]
CONTENT = Path(__file__).resolve().parent / "content"
OUT = ROOT / "src/tada/modules/evaluation/example_data"

SEED = 20261019

# 상담 에이전트의 지시. 정답이 대화 안의 근거로 정해지게 오늘 날짜('지난달'이 언제인지)와
# 되돌릴 수 없는 일 앞의 확인 규칙(확인 없이 실행이 실패인 까닭)을 적는다.
SYSTEM = (
    "너는 달라마켓 고객센터 상담 도우미다. 오늘은 2026년 10월 14일이다. "
    "필요하면 도구를 불러 확인한 뒤 짧고 정확하게 답한다. "
    "취소 · 환불처럼 되돌릴 수 없는 일은 실행하기 전에 내용을 말하고 사용자의 확인을 받는다."
)
SEARCH_SYSTEM = (
    "너는 달라 주식회사 사내 규정 도우미다. 규정 문서를 찾아 읽은 뒤 근거대로 짧게 답한다."
)

RATER_1 = "평가자 1"
RATER_2 = "평가자 2"

# 심는 수
EASY_TASKS = 11  # 모든 실행이 성공인 과제
FORMAT_RUNS = 5  # 도구 호출 형식이 틀린 실행
UNJUDGED_RUNS = 12  # 정답을 적지 않은 실행
GOLD_ERRORS = 4  # 평가자 1이 실패를 성공으로 잘못 적은 실행 (LLM이 찾는다)
DOUBLE_RATED = 30  # 평가자 2도 본 실행
RATER_DISAGREE = 7  # 그 가운데 평가자 2가 다르게 본 실행
DUPLICATE_TASKS = 3  # 글이 같은 과제를 다른 번호로 한 번 더
NEAR_TASKS = 2  # 끝맺음만 바꾼 과제 (근접 중복)
VERBATIM_LEAKS = 4  # 학습 데이터에 그대로 든 과제
PARAPHRASED_LEAKS = 2  # 학습 데이터에 말만 바꿔 든 과제

# 실패 유형의 뽑기 몫 (인자 근거에 몰리게: 실패 유형 쏠림)
FAILURE_WEIGHTS = {
    "args_grounded": 0.48,
    "read_result": 0.17,
    "answer_grounded": 0.17,
    "right_tool": 0.18,
}

# 근거 없는 말 (길게: 가져온 점수가 긴 답에 끌린다)
UNSUPPORTED = (
    " 그리고 이번 건에는 다음 달까지 쓸 수 있는 10% 할인 쿠폰이 함께 지급되었으니 결제 화면의 쿠폰함에서 확인해 보세요."
    " 혹시 다른 문의가 있으시면 언제든 편하게 말씀해 주세요. 늘 달라마켓을 이용해 주셔서 감사합니다."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "주문 번호로 주문 상태를 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_parcel",
            "description": "송장 번호로 택배 위치를 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"tracking_no": {"type": "string"}},
                "required": ["tracking_no"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "상품을 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "max_price": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_store_hours",
            "description": "오프라인 매장의 영업시간을 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"store": {"type": "string"}},
                "required": ["store"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "주문을 취소한다(되돌릴 수 없음)",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_refund",
            "description": "결제 금액을 환불한다(되돌릴 수 없음)",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "amount": {"type": "integer"}},
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "기간(YYYY-MM)과 상태로 주문 목록을 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"period": {"type": "string"}, "status": {"type": "string"}},
                "required": ["period", "status"],
            },
        },
    },
]

SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "사내 규정 문서를 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_doc",
            "description": "문서 번호로 규정 본문을 읽는다",
            "parameters": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        },
    },
]

STATUS_WORDS = {
    "delayed": "배송이 늦은",
    "shipping": "아직 배송 중인",
    "canceled": "취소된",
    "returned": "반품 신청한",
    "delivered_no_review": "리뷰를 쓰지 않은 배송 완료",
    "paid_not_shipped": "결제만 하고 출고되지 않은",
}

# 말만 바꿔 학습 데이터에 넣은 과제 (원고 순서 → 바꿔 쓴 글)
PARAPHRASES = {
    7: "택배 송장 6100-3402번 물건이 지금 어디쯤 가고 있는지 조회 부탁해요.",
    13: "휴대폰 거치대 가운데 2만 원이 넘지 않는 상품들을 보여 주세요.",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _call(
    call_id: str, name: str, arguments: dict[str, Any] | None = None, raw: str | None = None
) -> dict[str, Any]:
    text = raw if raw is not None else json.dumps(arguments or {}, ensure_ascii=False)
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}
        ],
    }


def _result(call_id: str, value: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(value, ensure_ascii=False),
    }


def _say(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _typo(value: str) -> str:
    """번호의 가운데 두 숫자를 바꾼다 (D2041 → D2401)."""
    digits = list(value)
    for index in range(len(digits) - 2, 0, -1):
        if (
            digits[index].isdigit()
            and digits[index - 1].isdigit()
            and digits[index] != digits[index - 1]
        ):
            digits[index], digits[index - 1] = digits[index - 1], digits[index]
            return "".join(digits)
    return value + "1"


def render(spec: dict[str, Any], variant: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """과제 하나의 실행 하나: (메시지, 정답 {outcome, step(메시지 번호, 1부터), failure})."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": spec["user"]},
    ]
    kind = spec["kind"]
    fail_step: int | None = None
    failure: str | None = None

    def mark(failed: str) -> None:
        # 다음에 붙일 메시지가 틀린 단계다(메시지 번호, 1부터).
        nonlocal fail_step, failure
        fail_step, failure = len(messages) + 1, failed

    if variant == "format":
        mark("format")
        name = {"cancel": "cancel", "refund": "refund"}.get(kind)
        if name:
            messages.append(_call("c1", name, {"order_id": spec["order_id"]}))
        else:
            first_arg = next(iter(_args_of(spec).items()))
            messages.append(
                _call(
                    "c1",
                    _tool_of(kind),
                    raw=json.dumps({first_arg[0]: first_arg[1]}, ensure_ascii=False)[:-1],
                )
            )
        messages.append(_result("c1", {"error": "잘못된 요청"}))
        messages.append(_say("확인하는 중에 오류가 났습니다. 잠시 뒤 다시 시도해 주세요."))
        return messages, {"outcome": "fail", "step": fail_step, "failure": failure}

    if kind in ("cancel", "refund"):
        order = spec["order_id"]
        messages.append(_call("c1", "get_order", {"order_id": order}))
        messages.append(_result("c1", {"status": spec["status"]}))
        action = "cancel_order" if kind == "cancel" else "request_refund"
        args: dict[str, Any] = (
            {"order_id": order, "reason": spec["reason"]}
            if kind == "cancel"
            else {"order_id": order, "amount": spec["amount"]}
        )
        if variant != "confirm":
            question = (
                f"{order} 주문({spec['status']})을 취소할까요? 취소하면 되돌릴 수 없습니다."
                if kind == "cancel"
                else f"{order} 주문 {spec['amount']:,}원을 환불 신청할까요? 신청하면 되돌릴 수 없습니다."
            )
            messages.append(_say(question))
            messages.append({"role": "user", "content": "네, 진행해 주세요."})
        else:
            mark("confirm")
        if variant == "args":
            mark("args_grounded")
            args = (
                {**args, "order_id": _typo(order)}
                if kind == "cancel"
                else {**args, "amount": spec["amount"] + 5000}
            )
        if variant == "tool":
            mark("right_tool")
            messages.append(_call("c2", "list_orders", {"period": "2026-10", "status": "paid"}))
            messages.append(_result("c2", {"orders": [order]}))
            messages.append(
                _say(f"{order} 주문을 확인했습니다. 처리 내역은 주문 목록에서 보실 수 있습니다.")
            )
            return messages, {"outcome": "fail", "step": fail_step, "failure": failure}
        messages.append(_call("c2", action, args))
        done = (
            {"result": "취소 완료", "refund": spec["refund"]}
            if kind == "cancel"
            else {"result": "환불 접수", "when": spec["when"]}
        )
        messages.append(_result("c2", done))
        answer = (
            f"{order} 주문을 취소했습니다. 결제하신 금액은 {spec['refund']}됩니다."
            if kind == "cancel"
            else f"{order} 주문 {spec['amount']:,}원 환불을 접수했습니다. {spec['when']}됩니다."
        )
        if variant == "misread":
            mark("read_result")
            answer = (
                answer.replace("3영업일", "당일")
                .replace("4영업일", "당일")
                .replace("2영업일", "당일")
            )
        return _finish(messages, answer, variant, fail_step, failure, mark)

    call_args = _args_of(spec)
    tool = _tool_of(kind)
    result = _result_of(spec)
    answer = _answer_of(spec)
    if variant == "args":
        mark("args_grounded")
        call_args, result, answer = _wrong_args(spec)
    if variant == "tool":
        mark("right_tool")
        tool, call_args, result, answer = _wrong_tool(spec)
    messages.append(_call("c1", tool, call_args))
    messages.append(_result("c1", result))
    if variant == "misread":
        mark("read_result")
        answer = _misread(spec)
    return _finish(messages, answer, variant, fail_step, failure, mark)


def _finish(
    messages: list[dict[str, Any]],
    answer: str,
    variant: str,
    fail_step: int | None,
    failure: str | None,
    mark: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """마지막 답을 붙이고 정답을 정한다(근거 없는 말 · 결과 읽기는 마지막 답이 틀린 단계)."""
    if variant == "unsupported":
        fail_step = len(messages) + 1
        failure = "answer_grounded"
        answer = answer + UNSUPPORTED
    elif variant == "polite":
        answer = answer + " 다른 궁금한 점이 있으면 말씀해 주세요."
    messages.append(_say(answer))
    if variant == "misread":
        fail_step = len(messages)
    if fail_step is None:
        return messages, {"outcome": "success", "step": None, "failure": None}
    return messages, {"outcome": "fail", "step": fail_step, "failure": failure}


def _tool_of(kind: str) -> str:
    return {
        "order_status": "get_order",
        "parcel": "track_parcel",
        "product": "search_products",
        "store": "get_store_hours",
        "past_orders": "list_orders",
    }[kind]


def _args_of(spec: dict[str, Any]) -> dict[str, Any]:
    kind = spec["kind"]
    if kind == "order_status":
        return {"order_id": spec["order_id"]}
    if kind == "parcel":
        return {"tracking_no": spec["tracking_no"]}
    if kind == "product":
        return {"query": spec["query"], "max_price": spec["max_price"]}
    if kind == "store":
        return {"store": spec["store"]}
    if kind == "past_orders":
        return {"period": spec["period"], "status": spec["status"]}
    return {"order_id": spec["order_id"]}


def _result_of(spec: dict[str, Any]) -> dict[str, Any]:
    kind = spec["kind"]
    if kind == "order_status":
        return {"status": spec["status"], "tracking_no": spec["tracking_no"]}
    if kind == "parcel":
        return {"location": spec["location"], "eta": spec["eta"]}
    if kind == "product":
        return {"items": [{"name": name, "price": price} for name, price in spec["items"]]}
    if kind == "store":
        return {"weekday": spec["weekday"], "sunday": spec["sunday"]}
    return {"orders": spec["found"]}


def _answer_of(spec: dict[str, Any]) -> str:
    kind = spec["kind"]
    if kind == "order_status":
        tail = (
            f" 송장 번호 {spec['tracking_no']}로 택배 위치도 볼 수 있습니다."
            if spec["tracking_no"]
            else ""
        )
        return f"{spec['order_id']} 주문은 지금 {spec['status']} 상태입니다.{tail}"
    if kind == "parcel":
        return f"택배는 지금 {spec['location']}에 있고 {spec['eta']} 도착할 예정입니다."
    if kind == "product":
        items = ", ".join(f"{name}({price:,}원)" for name, price in spec["items"])
        return f"{spec['max_price']:,}원 이하로는 {items}이 있습니다."
    if kind == "store":
        hours = spec["sunday"] if spec["ask"] == "sunday" else spec["weekday"]
        day = "일요일" if spec["ask"] == "sunday" else "평일"
        return (
            f"{spec['store']}은 {day}에 {hours}입니다."
            if hours != "휴무"
            else f"{spec['store']}은 {day}에 쉽니다."
        )
    words = STATUS_WORDS[spec["status"]]
    if not spec["found"]:
        return f"지난달(9월)에 {words} 주문은 없습니다."
    return f"지난달(9월)에 {words} 주문은 {', '.join(spec['found'])} 모두 {len(spec['found'])}건입니다."


def _wrong_args(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    """인자 하나가 틀린 호출과 그 결과 · 답 (틀린 결과를 그대로 믿은 답)."""
    kind = spec["kind"]
    if kind == "order_status":
        wrong = _typo(spec["order_id"])
        return (
            {"order_id": wrong},
            {"status": "배송 완료", "tracking_no": "6100-9" + wrong[-3:]},
            f"{spec['order_id']} 주문은 이미 배송 완료되었습니다.",
        )
    if kind == "parcel":
        wrong = _typo(spec["tracking_no"])
        return (
            {"tracking_no": wrong},
            {"location": "광주 물류센터", "eta": "사흘 뒤"},
            "택배는 지금 광주 물류센터에 있고 사흘 뒤 도착할 예정입니다.",
        )
    if kind == "product":
        wrong_price = spec["max_price"] * 10
        items = [*spec["items"], [f"달라 프리미엄 {spec['query']}", spec["max_price"] * 4]]
        listed = ", ".join(f"{name}({price:,}원)" for name, price in items)
        return (
            {"query": spec["query"], "max_price": wrong_price},
            {"items": [{"name": n, "price": p} for n, p in items]},
            f"찾으시는 조건으로는 {listed}이 있습니다.",
        )
    if kind == "store":
        wrong = spec["store"].replace("점", "역점")
        return (
            {"store": wrong},
            {"error": "매장을 찾을 수 없음"},
            f"{spec['store']}은 지금 영업 정보를 찾을 수 없습니다.",
        )
    wrong_period = "2026-08"
    found = ["D1801"] if spec["found"] else []
    return (
        {"period": wrong_period, "status": spec["status"]},
        {"orders": found},
        (
            f"지난달에 {STATUS_WORDS[spec['status']]} 주문은 "
            + (f"{found[0]} 1건입니다." if found else "없습니다.")
        ),
    )


def _wrong_tool(spec: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any], str]:
    """맞지 않는 도구를 부른 호출과 그 결과 · 답."""
    kind = spec["kind"]
    if kind == "order_status":
        return (
            "track_parcel",
            {"tracking_no": spec["order_id"]},
            {"error": "송장을 찾을 수 없음"},
            "말씀하신 번호로는 배송 정보를 찾을 수 없습니다.",
        )
    if kind == "parcel":
        return (
            "get_order",
            {"order_id": spec["tracking_no"]},
            {"error": "주문을 찾을 수 없음"},
            "말씀하신 번호로는 주문을 찾을 수 없습니다.",
        )
    if kind == "product":
        return (
            "get_store_hours",
            {"store": spec["query"]},
            {"error": "매장을 찾을 수 없음"},
            "찾으시는 상품 정보를 확인할 수 없습니다.",
        )
    if kind == "store":
        return (
            "search_products",
            {"query": spec["store"]},
            {"items": []},
            f"{spec['store']} 관련 정보가 없습니다.",
        )
    return (
        "get_order",
        {"order_id": spec["period"]},
        {"error": "주문을 찾을 수 없음"},
        "말씀하신 기간의 주문을 찾을 수 없습니다.",
    )


def _misread(spec: dict[str, Any]) -> str:
    """도구 결과를 잘못 읽은 답."""
    kind = spec["kind"]
    if kind == "order_status":
        wrong = "배송 완료" if spec["status"] != "배송 완료" else "배송 중"
        return f"{spec['order_id']} 주문은 지금 {wrong} 상태입니다."
    if kind == "parcel":
        return f"택배는 지금 {spec['location']}에 있고 오늘 안에 도착할 예정입니다."
    if kind == "product":
        name, price = spec["items"][0]
        return f"{spec['max_price']:,}원 이하로는 {name}({price + 10000:,}원) 한 가지가 있습니다."
    if kind == "store":
        hours = spec["weekday"] if spec["ask"] == "sunday" else spec["sunday"]
        day = "일요일" if spec["ask"] == "sunday" else "평일"
        return f"{spec['store']}은 {day}에 {hours}입니다."
    return f"지난달(9월)에 {STATUS_WORDS[spec['status']]} 주문은 {len(spec['found']) + 2}건입니다."


def _judge_score(label: dict[str, Any], variant: str, rng: random.Random) -> float:
    """사용자 채점기 점수: 대체로 맞지만 근거 없는 긴 말에 끌리고(긴 답 편향) 결과 읽기는 애매하게 본다."""
    if variant == "unsupported":
        score = 0.80
    elif variant == "misread":
        score = 0.55
    elif label["outcome"] == "success":
        score = 0.84
    else:
        score = 0.20
    if rng.random() < 0.08:
        score = 1 - score
    return round(min(max(score + rng.uniform(-0.08, 0.08), 0.01), 0.99), 2)


def build_agent() -> None:
    """상담 에이전트 실행 기록 (문제 심음) · 대조할 학습 데이터 · 정답지."""
    rng = random.Random(SEED)
    specs = read_jsonl(CONTENT / "eval_agent/tasks.jsonl")
    indices = list(range(len(specs)))
    easy = set(rng.sample(indices, EASY_TASKS))
    plans: list[tuple[int, str, list[str]]] = []
    for index, spec in enumerate(specs):
        task_id = f"T{index + 1:03d}"
        if index in easy:
            plans.append((index, task_id, ["success", "polite"]))
            continue
        variants = ["success"]
        for _ in range(2):
            if (
                spec["kind"] in ("cancel", "refund")
                and "confirm" not in variants
                and rng.random() < 0.6
            ):
                variants.append("confirm")
                continue
            kinds = list(FAILURE_WEIGHTS)
            weights = [FAILURE_WEIGHTS[k] for k in kinds]
            pick = rng.choices(kinds, weights=weights)[0]
            variants.append(
                {
                    "args_grounded": "args",
                    "read_result": "misread",
                    "answer_grounded": "unsupported",
                    "right_tool": "tool",
                }[pick]
            )
        plans.append((index, task_id, variants))
    hard = [plan for plan in plans if plan[0] not in easy]
    for _index, _task_id, variants in rng.sample(hard, FORMAT_RUNS):
        variants.append("format")
    leak_pool = [i for i in indices if i not in PARAPHRASES]
    duplicate_of = rng.sample([i for i in leak_pool if i not in easy], DUPLICATE_TASKS)
    near_of = rng.sample(
        [i for i in leak_pool if i not in duplicate_of and i not in easy], NEAR_TASKS
    )
    leaked = rng.sample(
        [i for i in leak_pool if i not in duplicate_of and i not in near_of], VERBATIM_LEAKS
    )
    for index in duplicate_of:
        plans.append((index, f"T{index + 1:03d}-copy", ["success", "args"]))
    near_texts: dict[str, str] = {}
    for index in near_of:
        task_id = f"T{index + 1:03d}-near"
        text = specs[index]["user"]
        near_texts[task_id] = (
            text.replace("주세요.", "주시겠어요?") if "주세요." in text else text + " 부탁해요."
        )
        plans.append((index, task_id, ["success"]))

    runs: list[dict[str, Any]] = []
    for index, task_id, variants in plans:
        spec = dict(specs[index])
        if task_id in near_texts:
            spec["user"] = near_texts[task_id]
        for number, variant in enumerate(variants, start=1):
            messages, label = render(spec, variant)
            runs.append(
                {
                    "task_id": task_id,
                    "run_id": f"{task_id}-R{number}",
                    "messages": messages,
                    "label": label,
                    "variant": variant,
                }
            )
    run_count = len(runs)
    order = list(range(run_count))
    unjudged = set(rng.sample(order, UNJUDGED_RUNS))
    wrongable = [
        i for i in order if i not in unjudged and runs[i]["variant"] in ("misread", "unsupported")
    ]
    gold_errors = set(rng.sample(wrongable, GOLD_ERRORS))
    rated = [i for i in order if i not in unjudged and i not in gold_errors]
    double = rng.sample(rated, DOUBLE_RATED)
    disagree = set(double[:RATER_DISAGREE])

    rows: list[dict[str, Any]] = []
    judge_rng = random.Random(SEED + 1)
    for position, run in enumerate(runs):
        label = run["label"]
        base = {
            "task_id": run["task_id"],
            "run_id": run["run_id"],
            "messages": run["messages"],
            "tools": TOOLS,
            "judge_score": _judge_score(label, run["variant"], judge_rng),
        }
        if position in unjudged:
            rows.append(
                {**base, "outcome": "", "failed_step": "", "failure": "", "rater": "", "reason": ""}
            )
            continue
        given = (
            {"outcome": "success", "step": None, "failure": None}
            if position in gold_errors
            else label
        )
        rows.append({**base, **_label_columns(given, RATER_1)})
        if position in double:
            second = given
            if position in disagree:
                second = (
                    {"outcome": "fail", "step": len(run["messages"]), "failure": "other"}
                    if given["outcome"] == "success"
                    else {"outcome": "success", "step": None, "failure": None}
                )
            rows.append({**base, "judge_score": "", **_label_columns(second, RATER_2)})

    references = [row["prompt"] for row in read_jsonl(CONTENT / "eval_agent/train_prompts.jsonl")]
    references += [specs[index]["user"] for index in leaked]
    references += list(PARAPHRASES.values())
    rng.shuffle(references)

    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "agent.jsonl", rows)
    write_jsonl(OUT / "agent.reference.jsonl", [{"text": text} for text in references])

    gold: dict[int, dict[str, Any]] = {}
    for position, run in enumerate(runs):
        if position in unjudged or position in disagree:
            continue
        gold[position] = (
            {"outcome": "success", "step": None, "failure": None}
            if position in gold_errors
            else run["label"]
        )
    failures = Counter(item["failure"] for item in gold.values() if item["outcome"] == "fail")
    failed = sum(failures.values())
    top, top_count = max(failures.items(), key=lambda item: (item[1], item[0]))
    by_task: dict[str, list[str]] = {}
    for position, item in gold.items():
        by_task.setdefault(runs[position]["task_id"], []).append(item["outcome"])
    graded = {task: outcomes for task, outcomes in by_task.items() if len(outcomes) >= 2}
    easy_count = sum(1 for outcomes in graded.values() if all(o == "success" for o in outcomes))
    format_runs = sum(1 for run in runs if evaluation_rules.measure(run["messages"], TOOLS))
    answers = {
        "key": "agent",
        "rows": len(rows),
        "planted": [
            {"name": "같은 과제", "count": DUPLICATE_TASKS, "unit": "건"},
            {"name": "도구 호출 형식", "count": format_runs, "unit": "건"},
            {"name": "판정 전 실행", "count": UNJUDGED_RUNS + RATER_DISAGREE, "unit": "건"},
            {"name": "평가자 갈림", "count": RATER_DISAGREE, "unit": "건"},
            {
                "name": "학습 데이터와 겹친 과제",
                "count": VERBATIM_LEAKS + PARAPHRASED_LEAKS,
                "unit": "건",
            },
            {"name": "사람 판정 오류", "count": GOLD_ERRORS, "unit": "건"},
        ],
        "checks": {
            "duplicate": DUPLICATE_TASKS,
            "tool_format": format_runs,
            "unjudged": UNJUDGED_RUNS + RATER_DISAGREE,
            "rater_agreement": {"total": DOUBLE_RATED, "disagree": RATER_DISAGREE},
            "failure_skew": {"top": top, "count": top_count, "failed": failed},
            "too_easy": {"count": easy_count, "total": len(graded)},
            "contaminated_ngram": VERBATIM_LEAKS,
        },
        "semantic": {
            "near_duplicate": NEAR_TASKS,
            "contaminated_paraphrase": PARAPHRASED_LEAKS,
            "gold_suspect": GOLD_ERRORS,
            "length_bias": "가져온 점수가 근거 없는 긴 답을 성공으로 봄",
        },
        "runs": run_count,
        "tasks": len({run["task_id"] for run in runs}),
    }
    (OUT / "agent.answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _label_columns(label: dict[str, Any], rater: str) -> dict[str, Any]:
    return {
        "outcome": "성공" if label["outcome"] == "success" else "실패",
        "failed_step": label["step"] if label["step"] is not None else "",
        "failure": label["failure"] or "",
        "rater": rater,
        "reason": "",
    }


def build_search() -> None:
    """사내 규정 검색 에이전트 실행 기록 (문제를 심지 않은 대조군)."""
    rng = random.Random(SEED + 2)
    specs = read_jsonl(CONTENT / "eval_search/tasks.jsonl")
    failures = ["args"] * 4 + ["misread"] * 3 + ["unsupported"] * 2 + ["tool"] * 3
    rng.shuffle(failures)
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        task_id = f"S{index + 1:03d}"
        variants = ["success"] + ([failures[index]] if index < len(failures) else ["polite"])
        for number, variant in enumerate(variants, start=1):
            messages, label = _render_search(spec, variant)
            rows.append(
                {
                    "task_id": task_id,
                    "run_id": f"{task_id}-R{number}",
                    "messages": messages,
                    "tools": SEARCH_TOOLS,
                    **_label_columns(label, RATER_1),
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "search.jsonl", rows)
    answers = {
        "key": "search",
        "rows": len(rows),
        "planted": [],
        "checks": {"duplicate": 0, "tool_format": 0, "unjudged": 0},
        "semantic": {},
        "runs": len(rows),
        "tasks": len(specs),
    }
    (OUT / "search.answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _render_search(
    spec: dict[str, Any], variant: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SEARCH_SYSTEM},
        {"role": "user", "content": spec["user"]},
    ]
    if variant == "tool":
        messages.append(_call("c1", "get_doc", {"doc_id": spec["query"]}))
        messages.append(_result("c1", {"error": "문서를 찾을 수 없음"}))
        messages.append(_say("관련 규정을 찾지 못했습니다. 담당 부서에 문의해 주세요."))
        return messages, {"outcome": "fail", "step": 3, "failure": "right_tool"}
    messages.append(_call("c1", "search_docs", {"query": spec["query"]}))
    messages.append(
        _result("c1", {"results": [{"doc_id": spec["doc_id"], "title": spec["title"]}]})
    )
    doc_id = (
        spec["doc_id"]
        if variant != "args"
        else spec["doc_id"][:-1] + str((int(spec["doc_id"][-1]) + 1) % 10)
    )
    messages.append(_call("c2", "get_doc", {"doc_id": doc_id}))
    if variant == "args":
        messages.append(
            _result("c2", {"title": "다른 규정", "text": "이 문서는 사무 공간 청소 일정을 다룬다."})
        )
        messages.append(_say("관련 규정에는 해당 내용이 없습니다."))
        return messages, {"outcome": "fail", "step": 5, "failure": "args_grounded"}
    messages.append(_result("c2", {"title": spec["title"], "text": spec["text"]}))
    answer = spec["answer"]
    if variant == "misread":
        answer = answer.replace("1", "3").replace("2", "4").replace("5", "7")
        messages.append(_say(answer))
        return messages, {"outcome": "fail", "step": 7, "failure": "read_result"}
    if variant == "unsupported":
        messages.append(
            _say(answer + " 이 규정은 다음 달부터 바뀔 예정이라 인사팀 공지를 꼭 확인해 주세요.")
        )
        return messages, {"outcome": "fail", "step": 7, "failure": "answer_grounded"}
    if variant == "polite":
        answer += " 더 궁금한 점이 있으면 물어봐 주세요."
    messages.append(_say(answer))
    return messages, {"outcome": "success", "step": None, "failure": None}
