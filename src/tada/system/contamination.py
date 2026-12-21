"""평가셋 오염 대조(모든 모듈): 학습 글이 평가 문항과 겹치는지 8-gram으로 잰다.

평가 문항의 낱말 가운데 학습 글과 같은 8-gram(낱말 8개 이어짐)에 드는 몫이 COVERAGE_LIMIT를 넘으면 겹친 것이다
(Tülu 3의 오염 검사와 같은 기준). 낱말은 정규화한 글(NFC · 소문자)의 글자 · 숫자 덩어리다(문장 부호는 뺀다).
문항이 8낱말보다 짧으면 낱말이 MIN_SHORT_WORDS 이상일 때만 그 낱말들이 학습 글에 그대로 이어져 있는지 본다
(짧은 인사 같은 문항이 아무 글에나 걸리지 않게).

8-gram은 말을 바꾸거나 다른 언어로 옮긴 문항을 놓친다. 그래서 8-gram에 걸리지 않은 학습 글마다 임베딩이 가까운
평가 문항을 후보로 고르고(semantic_candidates), 모듈이 LLM에 같은 문제인지 묻는다(임베딩 후보 + LLM 판정).

평가셋은 사용자가 가져와 표시한다(평가셋 대부분은 다시 나눠 줄 수 없어 TADA에 넣지 않는다). 대조는 이 PC 안에서만 한다
(LLM 판정을 켜면 후보 쌍의 글만 연결한 LLM에 보낸다).
DB를 모르는 계산(과 LLM에 같은 문제인지 묻기)만 둔다. 문항을 모으고 결과를 적는 일은 모듈이 한다.
"""

import asyncio
import hashlib
import itertools
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field

import httpx
import numpy as np

from tada.system import llm, neighbors
from tada.system.exceptions import ExternalServiceError
from tada.system.models import Connection
from tada.system.text import normalize_text

# 낱말 몇 개를 이어 겹침을 보나
NGRAM = 8

# 평가 문항의 낱말 가운데 겹친 8-gram에 든 몫이 이보다 크면 겹침
COVERAGE_LIMIT = 0.5

# 8낱말보다 짧은 문항은 낱말이 이 수 이상일 때만 통째로 이어져 있는지 본다
# (한국어는 낱말이 길어 '대한민국의 수도는 어디입니까'도 3낱말이다)
MIN_SHORT_WORDS = 3

# n-gram 열쇠의 길이(sha256 앞 바이트). 겹칠 확률은 무시할 만하고 메모리를 아낀다.
GRAM_KEY_BYTES = 8

# 뜻으로 견주기의 경계는 bge-m3로 잰 시험 셋(평가 문항 20 · 학습 지시 45)에서 정했다: 바꿔 쓴 문항은 0.80 이상,
# 영어로 옮긴 문항은 가장 먼 것이 0.68, 주제만 같은 다른 문제는 가장 가까운 것이 0.75, 상관없는 지시는 0.79였다.
# 그 셋에서 8-gram은 오염 15건 가운데 5건, 이 후보에 LLM 판정을 더하면 15건을 오탐 없이 잡았다.

# 학습 글마다 견줄 평가 문항 수 (가까운 것부터)
SEMANTIC_TOP = 3

# 후보로 삼는 코사인 하한 (옮긴 문항까지 들어오게 낮게 두고, 가르는 일은 LLM이 한다)
SEMANTIC_FLOOR = 0.65

# LLM 없이 임베딩만으로 겹침으로 보는 코사인 (주제만 같은 문제 · 상관없는 지시가 넘지 않는 높이)
SIMILAR_LIMIT = 0.9

# 데이터셋 단위: 어느 평가셋이든 문항 가운데 이 몫보다 많은 문항과 겹치면 학습셋의 출처 전체를 의심한다(Tülu 3)
DATASET_SHARE_LIMIT = 0.02

# LLM에 한 번에 묻는 후보 쌍 수와 함께 보내는 요청 수
JUDGE_BATCH = 10
JUDGE_CONCURRENCY = 4

# 대조 한 번에 LLM에 묻는 후보 쌍의 상한(가까운 쌍부터). 넘는 쌍은 임베딩 유사도로만 본다.
# 쌍마다 두 번(순서를 바꿔) 약 300토큰이라 상한까지 물어도 약 60만 토큰이다.
MAX_JUDGE_PAIRS = 2_000

# LLM 답의 최대 토큰 (쌍마다 한 줄 까닭 + 판정)
JUDGE_MAX_TOKENS = 1_500

# 판정에 보이는 글의 최대 글자 수 (긴 글은 앞부분만)
JUDGE_TEXT_CHARS = 1_200

# 까닭을 먼저 쓰게 한다(판정을 먼저 쓰면 까닭을 판정에 맞춰 지어낸다).
JUDGE_SYSTEM = """학습 데이터의 지시가 평가셋 문항을 베끼거나, 말을 바꾸거나, 다른 언어로 옮긴 것인지 가린다.
같은 문제(같은 조건 · 수 · 묻는 것)를 말만 바꾸거나 옮긴 것이면 yes, 주제만 같거나 수 · 조건 · 묻는 것이 다르면 no,
글만으로 가를 수 없으면 unsure.
답은 JSON 목록만: [{"ref": "r1", "why": "한 줄", "same": "yes|no|unsure"}] (why를 먼저 쓰고 그에 맞게 same을 고른다)"""

# LLM 답에서 겹침으로 보는 값
SAME_YES = "yes"


@dataclass(frozen=True)
class Match:
    """학습 글 하나가 가장 많이 겹친 평가 문항."""

    # 평가 문항 번호 (모듈이 준 번호)
    eval_id: int

    # 평가 문항의 낱말 가운데 겹친 몫 (0~1)
    coverage: float


@dataclass
class _Item:
    """평가 문항 하나의 낱말 수와 8-gram 열쇠들(앞에서부터)."""

    words: int
    grams: list[bytes] = field(default_factory=list)
    short: str | None = None


# 낱말: 글자 · 숫자 덩어리 (문장 부호 · 기호는 낱말을 가른다)
WORD = re.compile(r"\w+")


def words_of(text: str) -> list[str]:
    """대조에 쓰는 낱말들 (정규화 · 소문자 · 글자와 숫자 덩어리)."""
    return WORD.findall(normalize_text(text).lower())


class EvalIndex:
    """평가 문항들의 8-gram 색인. 학습 글마다 가장 많이 겹친 문항을 찾는다."""

    def __init__(self, items: Iterable[tuple[int, str]]) -> None:
        self._items: dict[int, _Item] = {}
        self._by_gram: dict[bytes, list[int]] = {}
        self._short: list[tuple[int, str]] = []
        for eval_id, text in items:
            words = words_of(text)
            if len(words) >= NGRAM:
                grams = [_gram(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)]
                self._items[eval_id] = _Item(words=len(words), grams=grams)
                for gram in set(grams):
                    self._by_gram.setdefault(gram, []).append(eval_id)
            elif len(words) >= MIN_SHORT_WORDS:
                self._short.append((eval_id, f" {' '.join(words)} "))

    def __len__(self) -> int:
        return len(self._items) + len(self._short)

    def best_match(self, text: str) -> Match | None:
        """학습 글이 COVERAGE_LIMIT를 넘게 겹친 평가 문항 가운데 가장 많이 겹친 것. 없으면 None."""
        words = words_of(text)
        best: Match | None = None
        if len(words) >= NGRAM:
            grams = {_gram(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}
            candidates = {eval_id for gram in grams for eval_id in self._by_gram.get(gram, ())}
            for eval_id in sorted(candidates):
                coverage = _coverage(self._items[eval_id], grams)
                if coverage > COVERAGE_LIMIT and (best is None or coverage > best.coverage):
                    best = Match(eval_id=eval_id, coverage=coverage)
        if best is None and self._short:
            padded = f" {' '.join(words)} "
            for eval_id, short in self._short:
                if short in padded:
                    return Match(eval_id=eval_id, coverage=1.0)
        return best


@dataclass(frozen=True)
class Candidate:
    """뜻으로 견줄 후보: 학습 글 하나와 임베딩이 가까운 평가 문항 하나."""

    # 학습 글 순서 (부른 쪽이 준 벡터 목록의)
    train: int

    # 평가 문항 순서 (부른 쪽이 준 벡터 목록의)
    eval: int

    # 코사인 유사도
    similarity: float


def semantic_candidates(
    train_vectors: np.ndarray,
    eval_vectors: np.ndarray,
    *,
    top: int = SEMANTIC_TOP,
    floor: float = SEMANTIC_FLOOR,
) -> list[Candidate]:
    """학습 글마다 코사인이 floor 이상인 평가 문항 위 top개. 가까운 쌍부터(같으면 학습 글 · 문항 순서)."""
    found = neighbors.nearest_in(train_vectors, eval_vectors, k=top)
    candidates = [
        Candidate(train=train, eval=int(eval_index), similarity=float(similarity))
        for train in range(len(found.indices))
        for eval_index, similarity in zip(
            found.indices[train], found.similarities[train], strict=True
        )
        if similarity >= floor
    ]
    return sorted(candidates, key=lambda c: (-c.similarity, c.train, c.eval))


def _gram(words: list[str]) -> bytes:
    return hashlib.sha256(" ".join(words).encode("utf-8")).digest()[:GRAM_KEY_BYTES]


def _coverage(item: _Item, grams: set[bytes]) -> float:
    """문항의 낱말 가운데 학습 글과 같은 8-gram에 든 몫."""
    covered = [False] * item.words
    for start, gram in enumerate(item.grams):
        if gram in grams:
            for position in range(start, start + NGRAM):
                covered[position] = True
    return sum(covered) / item.words


# ---------- LLM 판정 (뜻으로 찾은 후보가 같은 문제인가) ----------


async def judge_same(
    connection: Connection,
    pairs: Sequence[tuple[str, str]],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    on_progress: Callable[[int], Awaitable[None]] | None = None,
) -> tuple[list[str], int, str | None]:
    """(평가 문항, 학습 글) 쌍마다 LLM의 판정(yes · no · unsure, 앞에서부터 받은 만큼), 쓴 토큰, 실패했으면 그 까닭.

    묶음마다 쌍의 순서를 바꿔 두 번 묻고 두 답이 같을 때만 그 답, 엇갈리면 unsure다. 겹침으로 보면 그 과제를
    규칙으로 빼므로 한 번의 오판이 멀쩡한 문항을 지운다(gpt-5.4-mini가 '판교점 일요일 영업'과 '명동점 공휴일'을
    같은 문제로 본 적이 있다).
    JUDGE_BATCH쌍씩 묶어 JUDGE_CONCURRENCY건씩 함께 보낸다. 실패하면 그때까지 받은 판정만 돌려준다.
    on_progress는 묶음을 받을 때마다 받은 판정 수로 부른다(작업 진행률).
    """
    batches = [list(batch) for batch in itertools.batched(pairs, JUDGE_BATCH)]
    answers: list[str] = []
    tokens = 0
    for group in itertools.batched(batches, JUDGE_CONCURRENCY):
        try:
            replies = await asyncio.gather(
                *(_ask_same(connection, batch, transport=transport) for batch in group),
                *(_ask_same(connection, batch[::-1], transport=transport) for batch in group),
            )
        except ExternalServiceError as error:
            return answers, tokens, error.message
        forward, backward = replies[: len(group)], replies[len(group) :]
        for batch, (first, used), (second, used_again) in zip(
            group, forward, backward, strict=True
        ):
            size = len(batch)
            for number in range(1, size + 1):
                once = first.get(f"r{number}", "unsure")
                twice = second.get(f"r{size + 1 - number}", "unsure")
                answers.append(once if once == twice else "unsure")
            tokens += used + used_again
        if on_progress is not None:
            await on_progress(len(answers))
    return answers, tokens, None


async def _ask_same(
    connection: Connection,
    batch: list[tuple[str, str]],
    *,
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[dict[str, str], int]:
    """후보 쌍 묶음 하나를 LLM에 묻는다. ({ref: same}, 쓴 토큰). 못 받으면 ExternalServiceError."""
    body = "\n\n".join(
        f"r{number}\n평가 문항: {eval_text[:JUDGE_TEXT_CHARS]}\n학습 지시: {train_text[:JUDGE_TEXT_CHARS]}"
        for number, (eval_text, train_text) in enumerate(batch, start=1)
    )
    reply = await llm.chat(
        connection,
        messages=[
            llm.ChatMessage(role="system", content=JUDGE_SYSTEM),
            llm.ChatMessage(role="user", content=body),
        ],
        tools=[],
        max_tokens=JUDGE_MAX_TOKENS,
        transport=transport,
    )
    return _read_same(reply.content), reply.input_tokens + reply.output_tokens


def _read_same(reply: str) -> dict[str, str]:
    """LLM 답(JSON 목록)을 {ref: same}으로. 읽을 수 없으면 빈 사전(모두 unsure)."""
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end <= start:
        return {}
    try:
        rows = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return {
        row["ref"]: str(row.get("same", "")).strip().lower()
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict) and isinstance(row.get("ref"), str)
    }
