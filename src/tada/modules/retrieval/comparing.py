"""검색 버전 견주기(모델 모드의 리더보드): 같은 데이터로 학습한 버전들이 평가 질의마다 어떻게 갈렸는지.

맞혔는지는 '1위가 정답인가'로 잰다(질의마다 하나로 가를 수 있고, 주 지표 nDCG@10에서 가장 무게가 큰 자리다).
두 버전이 엇갈린 질의로 한쪽 부호 검정을 하고(분류와 같은 검정 · 문턱), 점수가 조금 달라도 엇갈린 질의가 몇 개뿐이면
우연과 가를 수 없다. 질의로 보기(items)는 버전 N개가 질의마다 1위로 고른 문서를 보인다: 모든 버전이 같은 다른 문서를
1위로 고른 질의는 판정 의심(빠진 정답일 수 있음), 모두 틀렸는데 제각각이면 애매, 같은 설정끼리 갈리면 흔들림.
데이터 지문이 다른 버전은 평가 질의 · 판정 · 문서가 달라 견주지 않는다.
"""

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.retrieval.models import Document, Judgment, ModelResult, Query
from tada.modules.retrieval.service import DOCUMENT_INPUT
from tada.system import training as training_service
from tada.system.db import any_id
from tada.system.exceptions import InvalidInputError
from tada.system.models import TrainedModel, TrainingStatus

# 엇갈림이 우연 범위인지 가르는 문턱(분류의 되돌림 문턱과 같은 값)
ROLLBACK_P = 0.1

# 칸마다 보일 질의 수 · 한 번에 1위와 견줄 수 있는 버전 수 · 질의로 보기 한 쪽의 상한
COMPARE_ITEMS_MAX = 50
MAX_AGREEMENT_VERSIONS = 200
MAX_ITEM_PAGE = 200

# 문서 글을 칸에 보일 때 자르는 길이(글자)
SNIPPET_CHARS = 80

NOT_DONE_MESSAGE = "다 학습한 버전만 견줄 수 있습니다."
OTHER_DATA_MESSAGE = (
    "데이터가 다른 버전은 견줄 수 없습니다(질의 · 판정 · 분할 · 문서가 바뀌었습니다)."
)
SAME_VERSION_MESSAGE = "서로 다른 버전 둘을 고르세요."

# 질의 칸: 앞 버전만 맞힘 · 뒤 버전만 맞힘 · 둘 다 틀림
KIND_A_ONLY = "a_only"
KIND_B_ONLY = "b_only"
KIND_BOTH_WRONG = "both_wrong"

# 질의로 보기의 칸: 모두 맞힘 · 갈림 · 모두 같은 다른 문서(판정 의심) · 모두 틀렸는데 제각각(애매)
KIND_ALL_RIGHT = "all_right"
KIND_SPLIT = "split"
KIND_SUSPECT = "suspect"
KIND_MIXED = "mixed"
# 거르기: 위 칸 + 틀린 버전 있음 · 흔들림(같은 설정의 버전끼리 갈림)
FILTER_WRONG = "wrong"
FILTER_SHAKY = "shaky"

# 같은 설정인지 볼 학습 설정 칸(베이스 모델 · 부모 버전과 함께)
SAME_SETTING_KEYS = ("lr", "epochs", "batch", "negatives", "doc_max_len")


@dataclass
class CompareItem:
    """두 버전이 갈렸거나 함께 틀린 평가 질의 하나(분류의 문장 자리)."""

    # 질의 번호 · 글
    record_id: int
    text: str
    # 정답 문서 글 · 앞 버전이 1위로 고른 문서 글 · 뒤 버전이 1위로 고른 문서 글
    label: str | None
    a_label: str | None
    b_label: str | None


@dataclass
class Comparison:
    """두 버전 견주기."""

    a: int
    b: int
    # 두 버전이 함께 잰 평가 질의 수와 네 칸(1위 기준)
    eval_count: int
    both_right: int
    a_only: int
    b_only: int
    both_wrong: int
    # 둘 다 틀렸는데 같은 다른 문서를 1위로 고른 질의 수(판정 의심)
    same_wrong: int
    # 엇갈린 질의의 한쪽 부호 검정 · 우연 범위인지
    p: float
    same: bool
    items: dict[str, list[CompareItem]] = field(default_factory=dict)


@dataclass
class Agreement:
    """기준 버전과 견준 버전 하나."""

    number: int
    won: int
    lost: int
    both_wrong: int
    p: float
    same: bool


@dataclass
class VersionItem:
    """평가 질의 하나와 버전마다 1위로 고른 문서."""

    record_id: int
    text: str
    # 정답 문서 글(첫 정답) · 지금도 같은 글(검색은 학습 뒤 정답이 바뀌어도 지문이 달라져 따로 본다)
    label: str | None
    current_label: str | None
    kind: str
    shaky: bool
    # 버전마다(요청한 차례) 1위 문서 글 · 그 점수
    picks: list[str | None]
    probs: list[float]
    # 버전마다 1위 문서 번호(판정 의심을 정답으로 붙일 때 쓴다)
    pick_ids: list[int | None]


@dataclass
class VersionItems:
    """버전 N개의 평가 질의들."""

    numbers: list[int]
    in_eval: bool
    total: int
    counts: dict[str, int]
    filtered_total: int
    items: list[VersionItem]
    # 고를 수 있는 답: 판정 의심 질의의 1위 문서(번호, 글)
    labels: list[tuple[int, str]]


# 버전마다 평가 질의 → (1위가 정답인지, 1위 문서 번호, 1위 점수)
Answers = dict[int, dict[int, tuple[bool, int | None, float]]]


def chance(won: int, lost: int) -> float:
    """엇갈린 질의로 본 한쪽 부호 검정: 더 많이 맞힌 쪽이 우연히 그만큼 앞설 확률."""
    return training_service.sign_test_p(min(won, lost), max(won, lost))


def is_chance(p: float) -> bool:
    """두 버전의 차이가 우연과 가를 수 없는지."""
    return p > ROLLBACK_P


async def compare(db: AsyncSession, *, dataset_id: int, a: int, b: int) -> Comparison:
    """두 버전을 평가 질의마다 견준다. 버전이 없으면 NotFoundError, 같은 버전 · 다 학습하지 않음 · 데이터가 다르면 InvalidInputError."""
    if a == b:
        raise InvalidInputError(SAME_VERSION_MESSAGE)
    first = await _done_model(db, dataset_id=dataset_id, number=a)
    second = await _done_model(db, dataset_id=dataset_id, number=b)
    if first.data_key is None or first.data_key != second.data_key:
        raise InvalidInputError(OTHER_DATA_MESSAGE)
    answers = await _answers(db, model_ids=[first.id, second.id])
    mine, theirs = answers.get(first.id, {}), answers.get(second.id, {})
    kinds: dict[str, list[int]] = {KIND_A_ONLY: [], KIND_B_ONLY: [], KIND_BOTH_WRONG: []}
    both_right = same_wrong = 0
    common = sorted(mine.keys() & theirs.keys())
    for query_id in common:
        first_right, first_top, _ = mine[query_id]
        second_right, second_top, _ = theirs[query_id]
        if first_right and second_right:
            both_right += 1
        elif first_right:
            kinds[KIND_A_ONLY].append(query_id)
        elif second_right:
            kinds[KIND_B_ONLY].append(query_id)
        else:
            kinds[KIND_BOTH_WRONG].append(query_id)
            same_wrong += first_top == second_top
    won, lost = len(kinds[KIND_B_ONLY]), len(kinds[KIND_A_ONLY])
    p = chance(won, lost)
    shown = {kind: ids[:COMPARE_ITEMS_MAX] for kind, ids in kinds.items()}
    shown_ids = [query_id for ids in shown.values() for query_id in ids]
    texts = await _query_texts(db, shown_ids)
    positives = await _first_positive(db, shown_ids)
    documents = await _document_texts(
        db,
        {doc for doc in positives.values()}
        | {mine[q][1] for q in shown_ids if mine[q][1] is not None}
        | {theirs[q][1] for q in shown_ids if theirs[q][1] is not None},
    )
    items = {
        kind: [
            CompareItem(
                record_id=query_id,
                text=texts.get(query_id, ""),
                label=documents.get(positives.get(query_id, -1)),
                a_label=documents.get(mine[query_id][1] or -1),
                b_label=documents.get(theirs[query_id][1] or -1),
            )
            for query_id in ids
        ]
        for kind, ids in shown.items()
    }
    return Comparison(
        a=a,
        b=b,
        eval_count=len(common),
        both_right=both_right,
        a_only=lost,
        b_only=won,
        both_wrong=len(kinds[KIND_BOTH_WRONG]),
        same_wrong=same_wrong,
        p=p,
        same=is_chance(p),
        items=items,
    )


async def agreement(
    db: AsyncSession, *, dataset_id: int, against: int, numbers: list[int]
) -> list[Agreement]:
    """버전들을 기준 버전(1위)과 평가 질의마다 견준다. 기준 버전이 없으면 NotFoundError, 다 학습하지 않았으면 InvalidInputError.

    다 학습하지 않았거나 데이터가 다르거나 함께 잰 질의가 없는 버전은 건너뛴다.
    """
    base = await _done_model(db, dataset_id=dataset_id, number=against)
    candidates = list(
        await db.scalars(
            select(TrainedModel).where(
                TrainedModel.dataset_id == dataset_id,
                TrainedModel.number.in_(numbers),
                TrainedModel.number != against,
                TrainedModel.status == TrainingStatus.DONE.value,
                TrainedModel.data_key == base.data_key,
            )
        )
    )
    answers = await _answers(db, model_ids=[base.id, *(model.id for model in candidates)])
    base_answers = answers.get(base.id, {})
    results = []
    for model in sorted(candidates, key=lambda item: item.number):
        mine = answers.get(model.id, {})
        common = base_answers.keys() & mine.keys()
        if not common:
            continue
        won = lost = both_wrong = 0
        for query_id in common:
            base_right, my_right = base_answers[query_id][0], mine[query_id][0]
            won += my_right and not base_right
            lost += base_right and not my_right
            both_wrong += not base_right and not my_right
        p = chance(won, lost)
        results.append(
            Agreement(
                number=model.number,
                won=won,
                lost=lost,
                both_wrong=both_wrong,
                p=p,
                same=is_chance(p),
            )
        )
    return results


async def items(
    db: AsyncSession,
    *,
    dataset_id: int,
    numbers: list[int],
    in_eval: bool,
    kind: str,
    limit: int,
    offset: int,
) -> VersionItems:
    """버전들이 평가 질의마다 1위로 고른 문서(k/N · 판정 의심 · 흔들림). 버전이 없으면 NotFoundError,
    다 학습하지 않았거나 데이터가 다르면 InvalidInputError. 검색은 평가 질의만 잰다(in_eval이 거짓이면 빈 목록)."""
    models = [await _done_model(db, dataset_id=dataset_id, number=number) for number in numbers]
    if len({model.data_key for model in models}) > 1 or any(m.data_key is None for m in models):
        raise InvalidInputError(OTHER_DATA_MESSAGE)
    empty_counts = {
        key: 0 for key in (KIND_ALL_RIGHT, KIND_SPLIT, KIND_SUSPECT, KIND_MIXED, FILTER_SHAKY)
    }
    if not in_eval or not models:
        return VersionItems(numbers, in_eval, 0, empty_counts, 0, [], [])
    answers = await _answers(db, model_ids=[model.id for model in models])
    same_setting: dict[tuple, list[int]] = {}
    for position, model in enumerate(models):
        same_setting.setdefault(_setting_key(model), []).append(position)
    twins = [positions for positions in same_setting.values() if len(positions) > 1]
    judged: list[tuple[int, int, str, bool]] = []
    counts = dict(empty_counts)
    query_ids = set.intersection(*(set(answers.get(model.id, {})) for model in models))
    for query_id in query_ids:
        picks = [answers[model.id][query_id] for model in models]
        right = [pick[0] for pick in picks]
        if all(right):
            item_kind = KIND_ALL_RIGHT
        elif not any(right):
            item_kind = KIND_SUSPECT if len({pick[1] for pick in picks}) == 1 else KIND_MIXED
        else:
            item_kind = KIND_SPLIT
        shaky = any(len({right[position] for position in positions}) > 1 for positions in twins)
        counts[item_kind] += 1
        counts[FILTER_SHAKY] += shaky
        judged.append((query_id, sum(right), item_kind, shaky))
    chosen = sorted(
        (item for item in judged if _matches(item[2], item[3], kind)),
        key=lambda item: (item[1], item[0]),
    )
    page = chosen[offset : offset + limit]
    page_ids = [query_id for query_id, *_ in page]
    texts = await _query_texts(db, page_ids)
    positives = await _first_positive(db, page_ids)
    top_ids = {
        answers[model.id][query_id][1]
        for model in models
        for query_id in page_ids
        if answers[model.id][query_id][1] is not None
    }
    documents = await _document_texts(db, set(positives.values()) | top_ids)
    suspects: dict[int, str] = {}
    result = []
    for query_id, _right, item_kind, shaky in page:
        picks = [answers[model.id][query_id] for model in models]
        label = documents.get(positives.get(query_id, -1))
        if item_kind == KIND_SUSPECT and picks[0][1] is not None:
            suspects[picks[0][1]] = documents.get(picks[0][1], "")
        result.append(
            VersionItem(
                record_id=query_id,
                text=texts.get(query_id, ""),
                label=label,
                current_label=label,
                kind=item_kind,
                shaky=shaky,
                picks=[documents.get(pick[1]) if pick[1] is not None else None for pick in picks],
                probs=[round(pick[2], 4) for pick in picks],
                pick_ids=[pick[1] for pick in picks],
            )
        )
    return VersionItems(
        numbers=numbers,
        in_eval=in_eval,
        total=len(judged),
        counts=counts,
        filtered_total=len(chosen),
        items=result,
        labels=sorted(suspects.items(), key=lambda item: item[1]),
    )


def _matches(item_kind: str, shaky: bool, wanted: str) -> bool:
    if wanted == FILTER_WRONG:
        return item_kind != KIND_ALL_RIGHT
    if wanted == FILTER_SHAKY:
        return shaky
    return item_kind == wanted


def _setting_key(model: TrainedModel) -> tuple:
    settings = model.settings or {}
    return (
        model.base_model,
        model.parent_id,
        *(settings.get(key) for key in SAME_SETTING_KEYS),
    )


async def _done_model(db: AsyncSession, *, dataset_id: int, number: int) -> TrainedModel:
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if model.status != TrainingStatus.DONE.value:
        raise InvalidInputError(NOT_DONE_MESSAGE)
    return model


async def _answers(db: AsyncSession, *, model_ids: list[int]) -> Answers:
    """버전마다 평가 질의 → (1위가 정답인지, 1위 문서 번호, 1위 점수)."""
    answers: Answers = {}
    for model_id, query_id, rank, top in await db.execute(
        select(
            ModelResult.trained_model_id, ModelResult.query_id, ModelResult.rank, ModelResult.top
        ).where(ModelResult.trained_model_id.in_(model_ids))
    ):
        first = top[0] if top else None
        answers.setdefault(model_id, {})[query_id] = (
            rank == 1,
            int(first[0]) if first else None,
            float(first[1]) if first else 0.0,
        )
    return answers


async def _query_texts(db: AsyncSession, query_ids: list[int]) -> dict[int, str]:
    if not query_ids:
        return {}
    rows = await db.execute(select(Query.id, Query.text).where(Query.id == any_id(query_ids)))
    return {query_id: text for query_id, text in rows}


async def _first_positive(db: AsyncSession, query_ids: list[int]) -> dict[int, int]:
    """질의마다 정답 문서 하나(등급이 높고 번호가 작은 것)."""
    if not query_ids:
        return {}
    found: dict[int, tuple[int, int]] = {}
    for query_id, document_id, grade in await db.execute(
        select(Judgment.query_id, Judgment.document_id, Judgment.grade).where(
            Judgment.query_id == any_id(query_ids), Judgment.grade >= 1
        )
    ):
        best = found.get(query_id)
        if best is None or (-grade, document_id) < (-best[1], best[0]):
            found[query_id] = (document_id, grade)
    return {query_id: document_id for query_id, (document_id, _grade) in found.items()}


async def _document_texts(db: AsyncSession, document_ids: set[int]) -> dict[int, str]:
    if not document_ids:
        return {}
    rows = await db.execute(
        select(Document.id, DOCUMENT_INPUT).where(Document.id == any_id(document_ids))
    )
    return {document_id: _snippet(text) for document_id, text in rows}


def _snippet(text: str) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= SNIPPET_CHARS else clean[: SNIPPET_CHARS - 1] + "…"
