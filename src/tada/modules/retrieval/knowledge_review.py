"""확정·보류·되돌리기와 근거 검증. 한 실행 안에서만 사실 번호와 업무 묶음을 연결한다."""

from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from tada.modules.retrieval import knowledge, origins, service
from tada.modules.retrieval.models import (
    Document,
    DocumentRevision,
    FactQuestion,
    Judgment,
    KnowledgeItem,
    KnowledgeProof,
    KnowledgeRun,
    Query,
)
from tada.system import datasets
from tada.system.db import any_id
from tada.system.exceptions import ConflictError, InvalidInputError, NotFoundError
from tada.system.models import Job


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    version: PositiveInt
    action: Literal["approve", "hold", "reject", "choose", "separate", "undo", "edit"]
    number: PositiveInt | None = None
    reason: str = Field(default="", max_length=500, pattern=r"^[^\x00]*$")
    text: str = Field(default="", max_length=500, pattern=r"^[^\x00]*$")
    members: list[PositiveInt] | None = Field(default=None, min_length=1, max_length=30)


async def get_run(
    db: AsyncSession, dataset_id: int, run_id: int, *, lock: bool = False
) -> KnowledgeRun:
    stmt = select(KnowledgeRun).where(
        KnowledgeRun.dataset_id == dataset_id, KnowledgeRun.id == run_id
    )
    if lock:
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    run = await db.scalar(stmt)
    if not run:
        raise NotFoundError("이 데이터셋에서 실행 기록을 찾지 못했습니다.")
    return run


async def list_runs(db: AsyncSession, dataset_id: int) -> list[dict]:
    await service.get_dataset(db, dataset_id=dataset_id)
    rows = await db.execute(
        select(KnowledgeRun, Job)
        .options(defer(KnowledgeRun.history))
        .outerjoin(Job, KnowledgeRun.job_id == Job.id)
        .where(KnowledgeRun.dataset_id == dataset_id)
        .order_by(KnowledgeRun.id.desc())
    )
    return [
        {
            "id": r.id,
            "plan": r.plan,
            "created_at": r.created_at,
            "calls": r.calls,
            "tokens": r.tokens,
            "status": "done" if r.completed else j.status if j else "failed",
            "cancel_requested": bool(j and j.cancel_requested),
            "phase": (j.result or {}).get("phase") if j else None,
            "error": j.error if j else None,
        }
        for r, j in rows
    ]


async def _proofs(
    db: AsyncSession, run: KnowledgeRun, *, lock: bool = False, with_sources: bool = True
) -> dict[int, list[dict]]:
    # 검색 시점에 같은 원문의 활성 조각을 다시 확인한다. 나누기를 취소해도 최초 원문을 잃지 않는다.
    did = run.dataset_id
    rows = (
        await db.execute(
            select(KnowledgeProof, KnowledgeItem.number)
            .join(KnowledgeItem, KnowledgeItem.id == KnowledgeProof.item_id)
            .where(KnowledgeItem.run_id == run.id, KnowledgeProof.dataset_id == did)
            .order_by(KnowledgeProof.id)
        )
    ).all()
    # 한 장문에서 인용이 수백 개 나와도 원문 본문은 버전별로 한 번만 가져온다.
    revisions = {
        r.id: r
        for r in await db.scalars(
            select(DocumentRevision).where(
                DocumentRevision.dataset_id == did,
                DocumentRevision.id == any_id({proof.revision_id for proof, _ in rows}),
            )
        )
    }
    ids = {rev.document_id for rev in revisions.values()}
    mapping = await knowledge.roots(db, did)
    members = defaultdict(list)
    for leaf, root in mapping.items():
        if root in ids:
            members[root].append(leaf)
    stmt = select(Document).where(
        Document.dataset_id == did,
        Document.id == any_id(ids | {leaf for group in members.values() for leaf in group}),
    )
    if lock:
        stmt = stmt.with_for_update(read=True).execution_options(populate_existing=True)
    docs = {doc.id: doc for doc in await db.scalars(stmt)}
    latest = await knowledge.revisions(db, did, ids)
    sources = (
        await origins.import_positions(db, did, ids)
        if not lock and with_sources
        else defaultdict(list)
    )
    result = defaultdict(list)
    locations = {}
    source_info = {}
    for proof, number in rows:
        rev = revisions.get(proof.revision_id)
        if rev is None:
            continue
        root = rev.document_id
        quote = rev.text[proof.start : proof.end]
        leaf = None
        if quote and not proof.invalidated and root in latest and rev.id == latest[root].id:
            for target in sorted(members[root], key=lambda i: (i != proof.leaf_id, i)):
                doc = docs.get(target)
                if not doc or doc.trashed_at or doc.replaced_at:
                    continue
                if target not in locations:
                    pos = rev.text.find(doc.text)
                    locations[target] = (
                        pos if pos >= 0 and rev.text.find(doc.text, pos + 1) < 0 else -1
                    )
                base = locations[target]
                if (base >= 0 and base <= proof.start and proof.end <= base + len(doc.text)) or (
                    base < 0 and quote in doc.text and rev.text.count(quote) == 1
                ):
                    leaf = doc
                    break
        if rev.id not in source_info and sources.get(root):
            source_info[rev.id] = origins.describe_positions(sources[root], rev.text)
        result[number].append(
            {
                "document_id": root,
                "leaf_id": leaf.id if leaf else None,
                "version": rev.version,
                "title": rev.title,
                "quote": quote,
                "start": proof.start,
                "end": proof.end,
                "migrated": rev.migrated,
                "current": leaf is not None,
                "row_version": docs[root].row_version if root in docs else None,
                "sources": source_info.get(rev.id, []),
            }
        )
    return result


async def _items(db: AsyncSession, run: KnowledgeRun):
    return {
        item.number: item
        for item in await db.scalars(
            select(KnowledgeItem)
            .where(KnowledgeItem.run_id == run.id, KnowledgeItem.dataset_id == run.dataset_id)
            .order_by(KnowledgeItem.number)
        )
    }


def _states(items, proofs):
    states = {}
    for n, item in items.items():
        if item.kind == "fact":
            valid = any(p["current"] for p in proofs[n])
            states[n] = item.state if valid else "stale"
    for n, item in items.items():
        if item.kind == "topic":
            members = item.content["members"]
            if any(states.get(i, "stale") == "stale" for i in members):
                states[n] = "stale"
            elif any(states[i] != "approved" for i in members) and item.state not in (
                "rejected",
                "held",
            ):
                states[n] = "blocked"
            else:
                states[n] = item.state
    return states


def _conflicts(item, states):
    return sorted(
        {
            link["number"]
            for link in item.content.get("links", [])
            if link["kind"] == "conflict"
            and states.get(link["number"]) not in ("rejected", "stale", None)
        }
    )


def _summary(item, states, proofs):
    n = item.number
    return {
        "number": n,
        "kind": item.kind,
        "state": states[n],
        "text": item.content.get("statement") or item.content.get("title"),
        "count": sum(p["current"] for p in proofs[n])
        if item.kind == "fact"
        else len(item.content["members"]),
        "conflicts": _conflicts(item, states) if states[n] not in ("stale", "rejected") else [],
        "relations": list(dict.fromkeys(link["kind"] for link in item.content.get("links", []))),
    }


async def _questions(db: AsyncSession, dataset_id: int, leaves: set[int]) -> list[dict]:
    """연결된 문서의 기존 판정만 표시한다. 사실 자체의 정답 여부를 추론하지 않는다."""
    if not leaves:
        return []
    rows = await db.execute(
        select(Query.id, Query.text, Judgment.document_id, Judgment.grade, Judgment.conflict)
        .join(Judgment, Judgment.query_id == Query.id)
        .where(
            Query.dataset_id == dataset_id,
            service.QUERY_ACTIVE,
            Judgment.dataset_id == dataset_id,
            Judgment.document_id == any_id(leaves),
        )
        .order_by(Judgment.conflict.desc(), Query.id, Judgment.document_id)
        .limit(25)
    )
    return [dict(row) for row in rows.mappings()]


async def browse(
    db: AsyncSession,
    run: KnowledgeRun,
    *,
    kind: str,
    state: str,
    q: str,
    offset: int,
    number: int | None,
):
    items = await _items(db, run)
    proofs = await _proofs(db, run)
    states = _states(items, proofs)
    summaries = {n: _summary(item, states, proofs) for n, item in items.items()}

    def detail(n):
        item = items[n]
        return {**summaries[n], "content": item.content, "proofs": proofs[n]}

    rows = [row for row in summaries.values() if row["kind"] == kind]
    counts = Counter(row["state"] for row in rows)
    counts["conflict"] = sum(bool(row["conflicts"]) for row in rows)
    rows = [
        row
        for row in rows
        if (state == "all" or (state == "conflict" and row["conflicts"]) or row["state"] == state)
        and q.casefold() in row["text"].casefold()
    ]
    rows.sort(key=lambda row: (not row["conflicts"], row["state"] != "draft", row["number"]))
    selected = None
    if number is None and offset < len(rows):
        number = rows[offset]["number"]
    if number in items:
        item = items[number]
        related = item.content.get("members", []) or [
            link["number"] for link in item.content.get("links", [])
        ]
        selected = {
            **detail(number),
            "questions": await _questions(
                db,
                run.dataset_id,
                {
                    p["leaf_id"]
                    for i in item.content.get("members", [number])
                    for p in proofs[i]
                    if p["current"]
                },
            ),
            "related": [detail(i) for i in dict.fromkeys(related) if i in items],
            "topics": [
                summaries[t.number]
                for t in items.values()
                if number in t.content.get("members", [])
            ],
        }
    return {
        "version": run.version,
        "counts": counts,
        "total": len(rows),
        "kinds": Counter(i.kind for i in items.values()),
        "rows": rows[offset : offset + 50],
        "selected": selected,
        "history": [
            {key: event[key] for key in ("number", "action", "at", "reason", "version")}
            for event in reversed(run.history)
        ],
    }


async def decide(db: AsyncSession, run: KnowledgeRun, decision: Decision):
    if not run.completed or run.version != decision.version:
        raise ConflictError("먼저 바뀐 검토 내용이 있습니다. 새로 고침한 뒤 다시 확인하세요.")
    items = await _items(db, run)
    proofs = await _proofs(db, run, lock=True)
    states = _states(items, proofs)
    action = decision.action
    number = decision.number
    item = items.get(number)
    changes = {}

    def change(target, state, content=None):
        changes[str(target.number)] = {"state": target.state, "content": target.content}
        target.state = state
        if content is not None:
            target.content = content

    if action == "undo":
        if not run.history or run.history[-1]["action"] == "undo":
            raise ConflictError("되돌릴 최근 결정이 없습니다.")
        event = run.history[-1]
        number = event["number"]
        for key, before in event["changes"].items():
            if int(key) not in items or states[int(key)] == "stale":
                raise ConflictError("근거가 변경되어 이 결정을 되돌릴 수 없습니다.")
            change(items[int(key)], before["state"], before["content"])
    else:
        if not item:
            raise NotFoundError("검토할 항목이 없습니다.")
        if states[number] == "stale" and not (action == "edit" and item.kind == "topic"):
            raise ConflictError("원문 근거가 바뀌었습니다. 다시 정리해 주세요.")
        others = _conflicts(item, states)
        if action in ("choose", "separate", "edit") and not decision.reason:
            raise InvalidInputError("판단 이유를 적어 주세요.")
        if action == "approve":
            if others or any(states.get(i) != "approved" for i in item.content.get("members", [])):
                raise ConflictError("충돌한 근거나 구성 사실을 먼저 확인하세요.")
            change(item, "approved")
        elif action in ("choose", "separate"):
            if not others or item.kind != "fact":
                raise InvalidInputError("충돌하는 상대가 없습니다.")
            if action == "choose":
                change(item, "approved")
                for other in others:
                    change(items[other], "rejected")
            else:
                for target in [item, *[items[i] for i in others]]:
                    links = [
                        {**link, "kind": "condition", "reason": decision.reason}
                        if link["kind"] == "conflict"
                        and (
                            (target == item and link["number"] in others)
                            or link["number"] == number
                        )
                        else link
                        for link in target.content["links"]
                    ]
                    change(target, "draft", {**target.content, "links": links})
        elif action == "edit":
            if not decision.text:
                raise InvalidInputError("수정할 문장을 적어 주세요.")
            if item.kind == "topic":
                members = decision.members or item.content["members"]
                if len(set(members)) != len(members) or any(
                    i not in items or items[i].kind != "fact" or states[i] == "stale"
                    for i in members
                ):
                    raise InvalidInputError("이 실행의 유효한 사실만 한 번씩 선택하세요.")
                change(item, "draft", {"title": decision.text, "members": members})
            else:
                change(item, "draft", {**item.content, "statement": decision.text})
        else:
            change(item, "held" if action == "hold" else "rejected")
        # 사실이 달라지면 해당 안내만 다시 검토한다.
        for topic in items.values():
            if (
                topic.kind == "topic"
                and topic.state == "approved"
                and any(str(i) in changes for i in topic.content["members"])
            ):
                change(topic, "draft")
    run.version += 1
    run.history = [
        *run.history,
        {
            "version": run.version,
            "at": datetime.now(UTC).isoformat(),
            "action": action,
            "number": number,
            "reason": decision.reason,
            "changes": changes,
        },
    ]
    await datasets.touch_dataset(db, dataset_id=run.dataset_id)
    await db.commit()
    return {"version": run.version}


async def purge(db: AsyncSession, dataset_id: int):
    """영구 삭제에 앞서 파생 문장과 사유 사본을 제거한다. 무관한 사실은 유지한다."""
    ids = set(
        await db.scalars(
            select(Document.id).where(
                Document.dataset_id == dataset_id, Document.trashed_at.is_not(None)
            )
        )
    )
    if not ids:
        return
    doomed = set(
        await db.scalars(
            select(KnowledgeProof.item_id)
            .join(DocumentRevision, KnowledgeProof.revision_id == DocumentRevision.id)
            .where(
                KnowledgeProof.dataset_id == dataset_id,
                (KnowledgeProof.leaf_id == any_id(ids))
                | (DocumentRevision.document_id == any_id(ids)),
            )
        )
    )
    if not doomed:
        return
    for run in await db.scalars(
        select(KnowledgeRun).where(KnowledgeRun.dataset_id == dataset_id).with_for_update()
    ):
        items = await _items(db, run)
        numbers = {i.number for i in items.values() if i.id in doomed}
        if not numbers:
            continue
        for item in items.values():
            if item.kind == "topic" and numbers.intersection(item.content["members"]):
                doomed.add(item.id)
            if item.kind == "fact":
                item.content = {
                    **item.content,
                    "links": [
                        link for link in item.content["links"] if link["number"] not in numbers
                    ],
                }
        await db.execute(
            delete(FactQuestion).where(
                FactQuestion.run_id == run.id,
                FactQuestion.number == any_id(numbers),
                FactQuestion.query_id.is_(None),
            )
        )
        run.version += 1
        run.history = []
    await db.execute(
        delete(KnowledgeItem).where(
            KnowledgeItem.dataset_id == dataset_id, KnowledgeItem.id == any_id(doomed)
        )
    )
