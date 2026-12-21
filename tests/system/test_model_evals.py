"""모델 평가의 바탕 테스트: 줄 · 열 열쇠 읽기, 학습 때 평가 분할 이름(기록이 없는 옛 버전은 test)."""

from tada.system import model_evals


def test_parse_target_reads_inside_and_outside_keys():
    # 실행
    inside = model_evals.parse_target("split:7", dataset_id=3)
    outside = model_evals.parse_target("data:9:split:4", dataset_id=3)

    # 확인: 안은 이 데이터셋, 밖은 그 데이터셋 · 모르는 모양은 None (자기 데이터셋을 밖 열로 더하는 것은 열 더하기가 막는다)
    assert inside is not None and outside is not None
    assert (inside.dataset_id, inside.split_id, inside.outside) == (3, 7, False)
    assert (outside.dataset_id, outside.split_id, outside.outside) == (9, 4, True)
    assert model_evals.parse_target("split:x", dataset_id=3) is None


def test_trained_eval_names_reads_the_record_and_falls_back_to_test_for_old_versions():
    # 실행 · 확인
    assert model_evals.trained_eval_names({"splits": {"train": ["train"], "eval": ["평가"]}}) == [
        "평가"
    ]
    assert model_evals.trained_eval_names({"splits": {"train": ["train"]}}) == []
    assert model_evals.trained_eval_names({"lr": 1e-5}) == ["test"]
