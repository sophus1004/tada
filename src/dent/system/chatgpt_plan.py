"""ChatGPT 구독의 공개 Responses API 전용 어댑터. 키 기반 공급자로 재시도하지 않는다."""

import json
from typing import Any
from uuid import UUID

import httpx

from dent.system import chatgpt_auth as auth
from dent.system import llm
from dent.system.exceptions import ExternalServiceError

BROKEN = "ChatGPT 응답이 완료되지 않았습니다. 작업 결과를 확인한 뒤 다시 시도하세요."
MODEL_ERROR = "ChatGPT 모델 목록을 읽지 못했습니다. 설정에서 계정과 사용 권한을 확인해 주세요."
NAMESPACE = "dent"


async def _fail(profile: UUID, code: str | None, status: int = 0) -> None:
    if code == "subscription_sharing_usage_limit_exceeded":
        async with auth.locked(profile):
            session = auth.read(profile)
            if session.access:
                session.paused = True
                auth.save(session)
        raise ExternalServiceError(auth.LIMIT)
    if status == 401 or code == "subscription_sharing_invalid_user":
        raise ExternalServiceError(auth.RELOGIN)
    if status == 403:
        raise ExternalServiceError(
            "이 계정 또는 워크스페이스에서 ChatGPT 구독 사용이 제한되었습니다. 권한을 확인하세요."
        )
    if status == 429:
        raise ExternalServiceError(
            "ChatGPT 요청 한도에 도달했습니다. 사용량을 확인한 뒤 다시 시도하세요."
        )
    if status == 503:
        raise ExternalServiceError(
            "ChatGPT 구독 연결을 지금 사용할 수 없습니다. 잠시 후 다시 시도하세요."
        )
    raise ExternalServiceError(
        f"ChatGPT 요청에 실패했습니다 (HTTP {status})." if status else BROKEN
    )


async def _request(client: httpx.AsyncClient, profile: UUID, body: dict | None = None) -> dict:
    token = await auth.access_token(client, profile)
    for attempt in range(2):
        method, route = ("GET", "models") if body is None else ("POST", "responses")
        async with client.stream(
            method,
            f"{auth.RESOURCE}/{route}",
            headers={"Authorization": f"Bearer {token}"},
            json=body,
        ) as response:
            if response.status_code == 401 and not attempt:
                token = await auth.access_token(client, profile, rejected=token)
                continue
            if not response.is_success:
                await response.aread()
                await _fail(profile, llm._error_code(response), response.status_code)
            if body is None:
                await response.aread()
                return response.json()
            # SSE의 data 여러 줄은 빈 줄까지 하나의 이벤트이다. 부분 결과로 도구를 실행하지 않는다.
            data = []
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                elif not line and data:
                    packet = "\n".join(data)
                    data.clear()
                    if packet == "[DONE]":
                        break
                    event = json.loads(packet)
                    kind = event.get("type")
                    if kind == "response.completed":
                        result = event["response"]
                        if result.get("status", "completed") != "completed" or result.get("error"):
                            await _fail(profile, (result.get("error") or {}).get("code"))
                        return result
                    if kind in ("error", "response.failed", "response.incomplete"):
                        error = (
                            (event.get("response") or {}).get("error")
                            or event.get("error")
                            or event
                        )
                        await _fail(profile, error.get("code"))
            break
    raise ExternalServiceError(BROKEN)


async def catalog(client: httpx.AsyncClient, profile: UUID) -> dict[str, str]:
    try:
        result = await _request(client, profile)
        return {
            m["slug"]: m.get("display_name") or m["slug"]
            for m in result["models"]
            if m.get("visibility") == "list" and m.get("slug")
        }
    except (httpx.HTTPError, KeyError, AttributeError, ValueError, TypeError):
        raise ExternalServiceError(MODEL_ERROR) from None


def _input(messages: list[llm.ChatMessage]) -> list[dict]:
    items = []
    for message in messages:
        if message.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": message.content,
                }
            )
            continue
        if message.content or not message.tool_calls:
            items.append(
                {
                    "role": "developer" if message.role == "system" else message.role,
                    "content": message.content,
                }
            )
        for call in message.tool_calls:
            items.append(
                {
                    "type": "function_call",
                    "namespace": NAMESPACE,
                    "name": call.name,
                    "call_id": call.id,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                }
            )
    return items


async def chat(
    client: httpx.AsyncClient,
    profile: UUID,
    model: str,
    messages: list[llm.ChatMessage],
    tools: list[llm.ToolSpec],
) -> llm.ChatReply:
    # 이 경로는 max_output_tokens, temperature, previous_response_id를 받지 않는다.
    body: dict[str, Any] = {
        "model": model,
        "store": False,
        "stream": True,
        "input": _input(messages),
    }
    if tools:
        body["tools"] = [
            {
                "type": "namespace",
                "name": NAMESPACE,
                "description": "DENT dataset tools",
                "tools": [
                    {
                        "type": "function",
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                        "strict": False,
                    }
                    for t in tools
                ],
            }
        ]
    try:
        response = await _request(client, profile, body)
        chunks = []
        calls = []
        names = {t.name for t in tools}
        for item in response["output"]:
            if item["type"] == "message":
                for part in item["content"]:
                    if part["type"] == "refusal":
                        raise ExternalServiceError(
                            "ChatGPT가 요청을 거절했습니다. 입력을 검토해 주세요."
                        )
                    if part["type"] == "output_text":
                        chunks.append(part["text"])
            elif item["type"] == "function_call":
                args = json.loads(item["arguments"])
                if (
                    item.get("namespace", NAMESPACE) != NAMESPACE
                    or item["name"] not in names
                    or not isinstance(args, dict)
                    or not item["call_id"]
                ):
                    raise ExternalServiceError(BROKEN)
                calls.append(llm.ToolCall(id=item["call_id"], name=item["name"], arguments=args))
        if not chunks and not calls:
            raise ExternalServiceError(BROKEN)
        usage = response.get("usage") or {}
        return llm.ChatReply(
            content="".join(chunks),
            tool_calls=calls,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise ExternalServiceError(BROKEN) from None
