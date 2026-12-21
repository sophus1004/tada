"""분할의 바탕 테스트: 해시 나누기(test 비율 · 폴드 · 늘 같음), 분할 이름으로 학습 자리 짐작, 나누기 계산(비율 · 라벨별), 학습 자리 글."""

import pytest

from tada.system import splits
from tada.system.exceptions import InvalidInputError
from tada.system.models import TrainingRole
from tada.system.splits import Amount, Unit


def test_split_puts_about_the_share_in_eval_and_is_stable():
    # 준비
    keys = [f"g{index}" for index in range(4_000)]

    # 실행
    fifteen = sum(splits.is_test_key(key) for key in keys) / len(keys)
    twenty = sum(splits.is_test_key(key, 20) for key in keys) / len(keys)

    # 확인: 몫만큼 평가에 들고, 몫을 늘리면 앞의 평가 열쇠는 그대로 평가에 남는다
    assert 0.12 < fifteen < 0.18
    assert 0.17 < twenty < 0.23
    assert all(splits.is_test_key(key, 20) for key in keys if splits.is_test_key(key, 15))


def test_fold_of_spreads_keys_over_folds():
    # 준비
    keys = [f"g{index}" for index in range(2_000)]

    # 실행
    folds = [splits.fold_of(key, 5) for key in keys]

    # 확인
    assert set(folds) == {0, 1, 2, 3, 4}
    assert min(folds.count(fold) for fold in range(5)) > 300


def test_guess_roles_reads_common_names_and_uses_validation_when_test_is_missing():
    # 실행
    full = splits.guess_roles(["train", " Test ", "validation", "unlabeled"])
    no_test = splits.guess_roles(["train", "validation"])

    # 확인
    assert full == {
        "train": TrainingRole.TRAIN,
        " Test ": TrainingRole.EVAL,
        "validation": TrainingRole.DEV,
        "unlabeled": TrainingRole.NONE,
    }
    assert no_test == {"train": TrainingRole.TRAIN, "validation": TrainingRole.EVAL}
    assert splits.guess_role("평가") == TrainingRole.EVAL


def test_assign_fills_shares_and_is_the_same_for_the_same_seed():
    # 준비: 크기 1인 단위 100개
    units = [Unit(key=f"u{index:03d}", size=1) for index in range(100)]
    amounts = [Amount(share=20), Amount()]

    # 실행
    first = splits.assign(units, amounts=amounts, method=splits.METHOD_RANDOM, seed=5)
    again = splits.assign(units, amounts=amounts, method=splits.METHOD_RANDOM, seed=5)
    other = splits.assign(units, amounts=amounts, method=splits.METHOD_RANDOM, seed=6)

    # 확인: 20개가 첫 자리, 나머지는 나머지 자리 · 같은 시드는 같은 결과
    assert sum(1 for place in first.values() if place == 0) == 20
    assert sum(1 for place in first.values() if place == splits.REST) == 80
    assert first == again
    assert first != other


def test_assign_by_label_keeps_a_minimum_in_the_rest_of_each_label():
    # 준비: 라벨 '가' 50개 · '나' 6개
    units = [Unit(key=f"a{index:02d}", size=1, label="가") for index in range(50)]
    units += [Unit(key=f"b{index}", size=1, label="나") for index in range(6)]

    # 실행: 라벨별 개수 3
    placed = splits.assign(
        units, amounts=[Amount(count=3)], method=splits.METHOD_LABEL_COUNT, seed=1
    )

    # 확인: '가'는 3개, '나'는 학습에 5개를 남기려고 1개만 뗀다
    taken = [key for key, place in placed.items() if place == 0]
    assert sum(1 for key in taken if key.startswith("a")) == 3
    assert sum(1 for key in taken if key.startswith("b")) == 1


def test_role_texts_and_parse_roles_round_trip_with_unassigned_items():
    # 준비
    roles = {3: TrainingRole.TRAIN, 5: TrainingRole.EVAL, None: TrainingRole.NONE}

    # 실행
    texts = splits.role_texts(roles)

    # 확인: 분할 없는 항목은 0으로 적고 다시 읽으면 같다
    assert texts == ["3:train", "5:eval", "0:none"]
    assert splits.parse_roles(texts) == roles
    with pytest.raises(InvalidInputError, match="두 자리"):
        splits.parse_roles(["3:train", "3:eval"])
