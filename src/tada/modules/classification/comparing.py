"""학습한 버전 견주기(모델 화면의 리더보드): 같은 데이터로 학습한 버전들이 평가셋 문장마다 어떻게 갈렸는지.

문장으로 보기(items)는 버전 N개가 문장마다 맞혔는지(k/N)를 보인다: 모든 버전이 같은 다른 라벨을 고른 문장은 라벨 의심,
모두 틀렸는데 제각각이면 애매, 같은 설정의 버전끼리 맞힘이 갈리면 흔들림(설정이 아니라 학습의 우연).

평가셋 문장마다 두 버전이 맞혔는지로 네 칸(둘 다 맞음 · 앞 버전만 맞힘 · 뒤 버전만 맞힘 · 둘 다 틀림)을 세고, 엇갈린 문장으로
한쪽 부호 검정을 한다(학습 에이전트가 버전을 유지 · 되돌릴 때 쓰는 검정 · 문턱과 같다). 점수가 조금 달라도 엇갈린 문장이
몇 개뿐이면 우연과 가를 수 없다. 맞혔는지는 학습할 때의 라벨로 잰다(버전마다 남긴 예측).
데이터 지문이 다른 버전은 평가셋이나 라벨이 달라 견주지 않는다.
"""

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.classification import training as classification_training
from tada.modules.classification.models import Label, ModelPrediction, Record
from tada.system import training as training_service
from tada.system.exceptions import InvalidInputError
from tada.system.models import TrainedModel, TrainingStatus

# 칸마다 보일 문장 수(엇갈린 문장은 보통 수십 개라 이만큼이면 다 보인다)
COMPARE_ITEMS_MAX = 50

# 한 번에 1위와 견줄 수 있는 버전 수(리더보드 한 데이터의 버전)
MAX_AGREEMENT_VERSIONS = 200

NOT_DONE_MESSAGE = "다 학습한 버전만 견줄 수 있습니다."
OTHER_DATA_MESSAGE = "데이터가 다른 버전은 견줄 수 없습니다(라벨이나 분할이 바뀌었습니다)."
SAME_VERSION_MESSAGE = "서로 다른 버전 둘을 고르세요."

# 문장 칸: 앞 버전만 맞힘 · 뒤 버전만 맞힘 · 둘 다 틀림(보일 문장이 있는 칸)
KIND_A_ONLY = "a_only"
KIND_B_ONLY = "b_only"
KIND_BOTH_WRONG = "both_wrong"


@dataclass
class CompareItem:
    """두 버전이 갈렸거나 함께 틀린 평가셋 문장 하나."""

    record_id: int
    text: str
    # 학습할 때의 라벨 · 앞 버전이 고른 라벨 · 뒤 버전이 고른 라벨(라벨을 지웠으면 None)
    label: str | None
    a_label: str | None
    b_label: str | None


@dataclass
class Comparison:
    """두 버전 견주기."""

    # 앞 버전 · 뒤 버전 번호
    a: int
    b: int
    # 두 버전이 함께 예측한 평가셋 문장 수와 네 칸
    eval_count: int
    both_right: int
    a_only: int
    b_only: int
    both_wrong: int
    # 둘 다 틀렸는데 같은 다른 라벨을 고른 문장 수(라벨 의심)
    same_wrong: int
    # 엇갈린 문장의 한쪽 부호 검정(더 많이 맞힌 쪽이 우연히 그만큼 앞설 확률) · 우연 범위인지(p > 문턱)
    p: float
    same: bool
    # 칸마다 문장(문장 번호 순, 칸마다 COMPARE_ITEMS_MAX개까지)
    items: dict[str, list[CompareItem]] = field(default_factory=dict)


@dataclass
class Agreement:
    """기준 버전과 견준 버전 하나."""

    number: int
    # 이 버전만 맞힘 · 기준 버전만 맞힘 · 둘 다 틀림
    won: int
    lost: int
    both_wrong: int
    p: float
    same: bool


def chance(won: int, lost: int) -> float:
    """엇갈린 문장으로 본 한쪽 부호 검정: 더 많이 맞힌 쪽이 우연히 그만큼 앞설 확률."""
    return classification_training.sign_test_p(min(won, lost), max(won, lost))


def is_chance(p: float) -> bool:
    """두 버전의 차이가 우연과 가를 수 없는지(학습 에이전트의 되돌림 문턱과 같은 기준)."""
    return p > classification_training.ROLLBACK_P


async def compare(db: AsyncSession, *, dataset_id: int, a: int, b: int) -> Comparison:
    """두 버전을 평가셋 문장마다 견준다. 버전이 없으면 NotFoundError, 같은 버전 · 다 학습하지 않음 · 데이터가 다르면 InvalidInputError."""
    if a == b:
        raise InvalidInputError(SAME_VERSION_MESSAGE)
    first = await _done_model(db, dataset_id=dataset_id, number=a)
    second = await _done_model(db, dataset_id=dataset_id, number=b)
    _check_same_data(first, second)
    answers = await _eval_answers(db, model_ids=[first.id, second.id])
    first_answers, second_answers = answers.get(first.id, {}), answers.get(second.id, {})
    kinds: dict[str, list[int]] = {KIND_A_ONLY: [], KIND_B_ONLY: [], KIND_BOTH_WRONG: []}
    both_right = same_wrong = 0
    common = sorted(first_answers.keys() & second_answers.keys())
    for record_id in common:
        label, first_pick = first_answers[record_id]
        _label, second_pick = second_answers[record_id]
        first_right, second_right = first_pick == label, second_pick == label
        if first_right and second_right:
            both_right += 1
        elif first_right:
            kinds[KIND_A_ONLY].append(record_id)
        elif second_right:
            kinds[KIND_B_ONLY].append(record_id)
        else:
            kinds[KIND_BOTH_WRONG].append(record_id)
            same_wrong += first_pick == second_pick
    won, lost = len(kinds[KIND_B_ONLY]), len(kinds[KIND_A_ONLY])
    p = chance(won, lost)
    shown = {kind: ids[:COMPARE_ITEMS_MAX] for kind, ids in kinds.items()}
    texts = await _texts(db, record_ids=[record_id for ids in shown.values() for record_id in ids])
    names = await _label_names(db, dataset_id=dataset_id)
    items = {
        kind: [
            CompareItem(
                record_id=record_id,
                text=texts.get(record_id, ""),
                label=names.get(first_answers[record_id][0]),
                a_label=names.get(first_answers[record_id][1]),
                b_label=names.get(second_answers[record_id][1]),
            )
            for record_id in ids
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
    """버전들을 기준 버전(예: 1위)과 평가셋 문장마다 견준다. 기준 버전이 없으면 NotFoundError, 다 학습하지 않았으면 InvalidInputError.

    다 학습하지 않았거나 기준 버전과 데이터가 다르거나 함께 예측한 평가셋 문장이 없는 버전은 건너뛴다
    (리더보드는 같은 데이터의 버전만 묻고, 견줄 문장이 없으면 우연인지 알 수 없다).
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
    answers = await _eval_answers(db, model_ids=[base.id, *(model.id for model in candidates)])
    base_answers = answers.get(base.id, {})
    results = []
    for model in sorted(candidates, key=lambda item: item.number):
        mine = answers.get(model.id, {})
        common = base_answers.keys() & mine.keys()
        if not common:
            continue
        won = lost = both_wrong = 0
        for record_id in common:
            label, base_pick = base_answers[record_id]
            _label, my_pick = mine[record_id]
            base_right, my_right = base_pick == label, my_pick == label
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


async def _done_model(db: AsyncSession, *, dataset_id: int, number: int) -> TrainedModel:
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if model.status != TrainingStatus.DONE.value:
        raise InvalidInputError(NOT_DONE_MESSAGE)
    return model


def _check_same_data(first: TrainedModel, second: TrainedModel) -> None:
    # 지문을 모르면 같은 데이터인지 알 수 없으니 견주지 않는다
    is_same = first.data_key is not None and first.data_key == second.data_key
    if not is_same:
        raise InvalidInputError(OTHER_DATA_MESSAGE)


async def _eval_answers(
    db: AsyncSession, *, model_ids: list[int]
) -> dict[int, dict[int, tuple[int | None, int | None]]]:
    """버전마다 평가셋 문장 → (학습할 때의 라벨, 버전이 고른 라벨)."""
    rows = await db.execute(
        select(
            ModelPrediction.model_id,
            ModelPrediction.record_id,
            ModelPrediction.label_id,
            ModelPrediction.predicted_label_id,
        ).where(ModelPrediction.model_id.in_(model_ids), ModelPrediction.in_eval)
    )
    answers: dict[int, dict[int, tuple[int | None, int | None]]] = {}
    for model_id, record_id, label_id, predicted_label_id in rows:
        answers.setdefault(model_id, {})[record_id] = (label_id, predicted_label_id)
    return answers


async def _texts(db: AsyncSession, *, record_ids: list[int]) -> dict[int, str]:
    if not record_ids:
        return {}
    rows = await db.execute(select(Record.id, Record.text).where(Record.id.in_(record_ids)))
    return {record_id: text for record_id, text in rows}


async def _label_names(db: AsyncSession, *, dataset_id: int) -> dict[int | None, str]:
    rows = await db.execute(select(Label.id, Label.name).where(Label.dataset_id == dataset_id))
    return {label_id: name for label_id, name in rows}


# ---------- 문장으로 보기: 버전 N개가 문장마다 맞혔는지(k/N) ----------

# 문장의 칸: 모든 버전이 맞힘 · 버전마다 갈림 · 모두 같은 다른 라벨(라벨 의심) · 모두 틀렸는데 제각각(애매)
KIND_ALL_RIGHT = "all_right"
KIND_SPLIT = "split"
KIND_SUSPECT = "suspect"
KIND_MIXED = "mixed"

# 거르기: 위 칸 + 틀린 버전 있음(wrong) · 흔들림(shaky: 같은 설정의 버전끼리 맞힘이 갈림)
FILTER_WRONG = "wrong"
FILTER_SHAKY = "shaky"

# 한 쪽에 보일 문장 수 상한
MAX_ITEM_PAGE = 200

# 같은 설정인지 볼 학습 설정 칸(베이스 모델 · 부모 버전과 함께)
SAME_SETTING_KEYS = ("lr", "epochs", "batch", "max_len", "folds")


@dataclass
class VersionItem:
    """문장 하나와 버전마다 고른 라벨."""

    record_id: int
    text: str
    # 학습할 때의 라벨 · 지금 라벨(그 뒤 고쳤으면 다르다)
    label: str | None
    current_label: str | None
    # 칸(KIND_*) · 같은 설정의 버전끼리 맞힘이 갈렸는지
    kind: str
    shaky: bool
    # 버전마다(요청한 차례) 고른 라벨 · 그 확률
    picks: list[str | None]
    probs: list[float]


@dataclass
class VersionItems:
    """버전 N개의 문장들(평가셋 또는 학습 쪽)."""

    numbers: list[int]
    in_eval: bool
    # 모든 버전이 예측한 문장 수와 칸마다 수(흔들림 포함)
    total: int
    counts: dict[str, int]
    # 거른 문장 수와 한 쪽
    filtered_total: int
    items: list[VersionItem]
    # 데이터셋의 라벨(번호, 이름): 화면이 라벨을 바꿀 때 번호를 찾는다
    labels: list[tuple[int, str]]


def _setting_key(model: TrainedModel) -> tuple:
    settings = model.settings or {}
    return (model.base_model, model.parent_id, *(settings.get(key) for key in SAME_SETTING_KEYS))


def _matches(kind: str, shaky: bool, wanted: str) -> bool:
    if wanted == FILTER_WRONG:
        return kind != KIND_ALL_RIGHT
    if wanted == FILTER_SHAKY:
        return shaky
    return kind == wanted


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
    """버전들이 문장마다 고른 라벨(버전 차례는 numbers 그대로). 버전이 없으면 NotFoundError, 다 학습하지 않았거나 데이터가 다르면 InvalidInputError.

    맞혔는지는 학습할 때의 라벨로 잰다. 틀린 버전이 많은 문장부터(같으면 문장 번호 순).
    """
    models = [await _done_model(db, dataset_id=dataset_id, number=number) for number in numbers]
    for model in models[1:]:
        _check_same_data(models[0], model)
    rows = await db.execute(
        select(
            ModelPrediction.model_id,
            ModelPrediction.record_id,
            ModelPrediction.label_id,
            ModelPrediction.predicted_label_id,
            ModelPrediction.predicted_prob,
        ).where(
            ModelPrediction.model_id.in_([model.id for model in models]),
            ModelPrediction.in_eval == in_eval,
        )
    )
    by_record: dict[int, dict[int, tuple[int | None, int | None, float]]] = {}
    for model_id, record_id, label_id, predicted_label_id, prob in rows:
        by_record.setdefault(record_id, {})[model_id] = (label_id, predicted_label_id, float(prob))
    # 같은 설정의 버전들(흔들림: 이들끼리 맞힘이 갈리면 설정이 아니라 학습의 우연이다)
    same_setting: dict[tuple, list[int]] = {}
    for position, model in enumerate(models):
        same_setting.setdefault(_setting_key(model), []).append(position)
    twins = [positions for positions in same_setting.values() if len(positions) > 1]

    judged: list[tuple[int, int, str, bool]] = []
    counts = {
        key: 0 for key in (KIND_ALL_RIGHT, KIND_SPLIT, KIND_SUSPECT, KIND_MIXED, FILTER_SHAKY)
    }
    for record_id, answers in by_record.items():
        if len(answers) < len(models):
            continue
        label = answers[models[0].id][0]
        picks = [answers[model.id][1] for model in models]
        right = [pick == label for pick in picks]
        if all(right):
            item_kind = KIND_ALL_RIGHT
        elif not any(right):
            item_kind = KIND_SUSPECT if len(set(picks)) == 1 else KIND_MIXED
        else:
            item_kind = KIND_SPLIT
        shaky = any(len({right[position] for position in positions}) > 1 for positions in twins)
        counts[item_kind] += 1
        counts[FILTER_SHAKY] += shaky
        judged.append((record_id, sum(right), item_kind, shaky))

    chosen = sorted(
        (item for item in judged if _matches(item[2], item[3], kind)),
        key=lambda item: (item[1], item[0]),
    )
    page = chosen[offset : offset + limit]
    page_ids = [record_id for record_id, *_ in page]
    records = {}
    if page_ids:
        found = await db.execute(
            select(Record.id, Record.text, Record.label_id).where(Record.id.in_(page_ids))
        )
        records = {record_id: (text, label_id) for record_id, text, label_id in found}
    names = await _label_names(db, dataset_id=dataset_id)
    result = []
    for record_id, _right, item_kind, shaky in page:
        answers = by_record[record_id]
        text, current = records.get(record_id, ("", None))
        result.append(
            VersionItem(
                record_id=record_id,
                text=text,
                label=names.get(answers[models[0].id][0]),
                current_label=names.get(current),
                kind=item_kind,
                shaky=shaky,
                picks=[names.get(answers[model.id][1]) for model in models],
                probs=[round(answers[model.id][2], 4) for model in models],
            )
        )
    return VersionItems(
        numbers=numbers,
        in_eval=in_eval,
        total=len(judged),
        counts=counts,
        filtered_total=len(chosen),
        items=result,
        labels=sorted(
            ((label_id, name) for label_id, name in names.items() if label_id is not None),
            key=lambda item: item[1],
        ),
    )
