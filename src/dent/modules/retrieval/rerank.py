"""원문 후보만 다시 읽는다. 정답 판정과 학습 질문은 재순위화 입력에 포함하지 않는다."""

import asyncio
import logging
import math
import re
import threading
import time
from dataclasses import replace
from pathlib import Path

from dent.modules.retrieval import question_agent
from dent.modules.retrieval.cross_encoder import CrossEncoder
from dent.modules.retrieval.schemas import SearchRerankRead
from dent.modules.retrieval.search_index import Match
from dent.modules.retrieval.search_order import Order
from dent.system import base_models
from dent.system.config import get_settings

WINDOW = 10
TIMEOUT_S = 60
IDLE_S = 600
MODEL = base_models.BGE_RERANKER
logger = logging.getLogger(__name__)
_WEEKDAY = re.compile(r"[월화수목금토일]요일")
# 하위 후보의 낮은 점수 차이만으로 기존 순위를 크게 뒤집지 않는다.
SCORE_RANGE = 4.0
_AUDIENCE = re.compile(r"(?<![가-힣])(?:개인|단체)(?=과|와|은|는|이|가|의|에|로|\s|$)")


def folder() -> Path | None:
    path = base_models.base_folder(get_settings(), MODEL.name)
    if not (path / base_models.MANIFEST_NAME).is_file():
        return None
    if not all(
        (path / item).is_file() for item in ("model.safetensors", "config.json", "tokenizer.json")
    ):
        return None
    return path


class LocalModel:
    """Hold at most one encoder. A cancelled request cannot release a running GPU call."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = None
        self._stamp = None
        self._timer = None

    def _release(self):
        with self._lock:
            if self._timer is threading.current_thread():
                self._loaded = None
                self._timer = None

    def predict(self, path, pairs):
        if not self._lock.acquire(blocking=False):
            raise BlockingIOError
        try:
            stamp = (
                path,
                (path / base_models.MANIFEST_NAME).stat().st_mtime_ns,
                (path / "model.safetensors").stat().st_mtime_ns,
            )
            if self._loaded is None or stamp != self._stamp:
                self._loaded = None
                self._loaded = CrossEncoder(path)
                self._stamp = stamp
            return self._loaded.score(pairs)
        finally:
            if self._timer:
                self._timer.cancel()
            if self._loaded is not None:
                self._timer = threading.Timer(IDLE_S, self._release)
                self._timer.daemon = True
                self._timer.start()
            self._lock.release()


local = LocalModel()


def reorder(
    rows: list[Match],
    questions: dict[int, str],
    scores: dict[int, dict[int, float]],
    order: Order | None,
    subjects: set[str],
    bodies: dict[int, str],
) -> tuple[list[Match], dict[int, float]]:
    """한 요구당 한 자리를 먼저 확보한 뒤 원 질문 순위로 보충한다."""
    prior = {row.document_id: i for i, row in enumerate(rows, 1)}
    selected: dict[int, Match] = {}
    shown = {}

    def ranked(number):
        # 관련도가 비슷할 때는 임베딩·검토 근거의 기존 순위를 우선한다.
        days = set(_WEEKDAY.findall(questions[number]))
        audience = set(_AUDIENCE.findall(questions[number]))
        floor = max(scores[number].values()) - SCORE_RANGE

        def mismatches(doc):
            # 한 요일을 지정했는데 원문이 다른 요일만 명시하면 가중치를 낮춘다.
            mentioned = set(_WEEKDAY.findall(bodies[doc]))
            mismatch = len(days) == 1 and len(mentioned) == 1 and days != mentioned
            if len(audience) == 1:
                applies = set(_AUDIENCE.findall(bodies[doc]))
                mismatch = mismatch or (len(applies) == 1 and audience != applies)
            return mismatch

        def relevance(row):
            doc = row.document_id
            logit = max(floor, scores[number][doc])
            return logit - 0.75 * math.log(prior[doc]) - (2.0 if mismatches(doc) else 0.0)

        proposed = sorted(rows, key=relevance, reverse=True)
        # 단일 질문에서 점수 차가 작으면 기존 첫 근거를 보존한다. 시점·지점 판단은 이후에 적용한다.
        if len(questions) == 1 and proposed[0].document_id != rows[0].document_id:
            current = rows[0]
            if scores[number][proposed[0].document_id] - scores[number][
                current.document_id
            ] <= 2 and not mismatches(current.document_id):
                proposed.remove(current)
                proposed.insert(0, current)
        if order is None:
            return proposed
        text = questions[number]
        return order.rank(text, proposed, subject=question_agent.single_subject(text, subjects))

    def choose(row, number):
        doc = row.document_id
        if doc not in selected:
            selected[doc] = replace(row, parts=[], paired_with=None)
        if number:
            selected[doc].parts.append(number)
        if number or doc not in shown:
            shown[doc] = max(shown.get(doc, -math.inf), scores[number][doc])

    by_part = {n: ranked(n) for n in questions if n}
    for number, matches in by_part.items():
        choose(matches[0], number)

    # 같은 원문이 여러 질문에서 1위면 조건별 예외를 담은 차순위도 한 자리씩 검토한다.
    alternatives = []
    previous_parts = {n: m.document_id for m in rows for n in m.parts}
    # 서로 다른 근거가 한 곳으로 합쳐질 때 원래의 다른 근거부터 보존한다.
    for number, matches in by_part.items():
        if len(selected[matches[0].document_id].parts) > 1 and len(matches) > 1:
            previous = previous_parts.get(number)
            if previous is not None and previous not in selected:
                alternative = next(row for row in matches if row.document_id == previous)
                choose(alternative, 0)
                shown[previous] = scores[number][previous]
            else:
                alternatives.append((matches[1], number))

    original = ranked(0)
    # 재정렬로 어느 쪽이 먼저 나와도 검토자가 연결한 충돌의 양쪽을 보인다.
    peers = {}
    for row in rows:
        if row.paired_with in prior:
            peers.setdefault(row.paired_with, []).append(row.document_id)
            peers.setdefault(row.document_id, []).append(row.paired_with)
    lookup = {m.document_id: m for m in original}
    for row, number in alternatives:
        if row.document_id not in selected:
            choose(row, 0)
            shown[row.document_id] = scores[number][row.document_id]
    for row in [*selected.values(), *original]:
        choose(row, 0)
        for other in peers.get(row.document_id, ()):
            if other not in selected:
                choose(lookup[other], 0)
                selected[other].paired_with = row.document_id
    ranked_rows = list(selected.values())
    # 기본 3건 보기에서 마지막 한 자리 때문에 연결된 충돌 한쪽만 보이지 않게 한다.
    if len(ranked_rows) > 3:
        second, left, right = ranked_rows[1:4]
        if (
            right.paired_with == left.document_id
            and not second.parts
            and second.document_id not in peers
            and not second.paired_with
            and prior[second.document_id] > 2
            and scores[0][second.document_id] - scores[0][left.document_id] <= 2.0
        ):
            ranked_rows[1:4] = [left, right, second]
    return ranked_rows, shown


async def apply(rows, texts, bodies, failed_parts, order, subjects, warnings):
    started = time.perf_counter()
    info = SearchRerankRead(model=MODEL.name, status="skipped", candidates=len(rows))
    if len(rows) < 2:
        return rows, info, {}
    path = folder()
    if path is None:
        info.status = "unavailable"
        warnings.append(
            "재순위화 모델이 준비되지 않아 기존 순위를 표시합니다. 모델을 받은 뒤 다시 검색하세요."
        )
        return rows, info, {}
    questions = {i: q for i, q in enumerate(texts) if i == 0 or i not in failed_parts}
    pairs = [(q, bodies[r.document_id].strip()) for q in questions.values() for r in rows]
    try:
        results = await asyncio.wait_for(
            asyncio.to_thread(local.predict, path, pairs), timeout=TIMEOUT_S
        )
        if len(results) != len(pairs) or any(not math.isfinite(s) for s, _ in results):
            raise ValueError("재순위화 결과가 올바르지 않습니다.")
        scores = iter(s for s, _ in results)
        by_question = {i: {r.document_id: next(scores) for r in rows} for i in questions}
    except BlockingIOError:
        info.status = "failed"
        warnings.append(
            "다른 검색에서 재순위화 모델을 사용 중이라 기존 순위를 표시합니다. 잠시 후 다시 시도하세요."
        )
    except Exception as exc:  # noqa: BLE001 - optional native backend, preserve ordinary search
        # Optional ML dependencies and GPU kernels can raise backend-specific exceptions.
        logger.warning("Local reranker unavailable (%s)", type(exc).__name__)
        info.status = "failed"
        warnings.append(
            "재순위화를 완료하지 못해 기존 순위를 표시합니다. 모델 파일과 사용 가능한 메모리를 확인하세요."
        )
    finally:
        info.ms = (time.perf_counter() - started) * 1000
    if info.status == "failed":
        return rows, info, {}
    info.truncated = sum(cut for _, cut in results)
    if info.truncated:
        warnings.append(
            f"재순위화 입력 길이를 넘어 질문·원문 {info.truncated}쌍은 일부만 비교했습니다. 원문을 확인하세요."
        )
    ranked, shown = reorder(rows, questions, by_question, order, subjects, bodies)
    info.status = "applied"
    return ranked, info, shown
