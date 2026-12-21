"""분류 학습과 모델 평가의 라벨별 통계 및 매크로 평균."""

import statistics
from collections import Counter
from typing import Any

import numpy as np

MAX_CONFUSIONS = 6
LACK_RECALL = 0.9


def label_metrics(
    truth: np.ndarray, predicted: np.ndarray, labels: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """라벨별로 배열 전체를 반복해서 훑지 않고, 정답·예측·적중 수를 한 번씩 센다."""
    if truth.shape != predicted.shape:
        raise ValueError("정답과 예측 수가 다릅니다.")
    size = len(labels)
    supports = np.bincount(truth, minlength=size)
    choices = np.bincount(predicted, minlength=size)
    correct = truth == predicted
    hits = np.bincount(truth[correct], minlength=size)
    per_label = []
    present = []
    for index, name in enumerate(labels):
        support, chosen, hit = int(supports[index]), int(choices[index]), int(hits[index])
        precision = hit / chosen if chosen else 0.0
        recall = hit / support if support else 0.0
        f1 = 2 * hit / (chosen + support) if chosen + support else 0.0
        if support:
            present.append((precision, recall, f1))
        per_label.append(
            {
                "name": name,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": support,
                "wrong": support - hit,
            }
        )
    # 반올림은 최종 표시 직전에만 한다. 버전 점수와 리더보드 F1도 반드시 같은 값이다.
    accuracy = float(correct.mean()) if len(truth) else 0.0
    averages = np.mean(present, axis=0) if present else (0.0, 0.0, 0.0)
    board = [
        {"name": name, "value": round(float(value), 4)}
        for name, value in zip(
            ("Accuracy", "Precision", "Recall", "F1"), (accuracy, *averages), strict=True
        )
    ]
    return board, per_label


def training_metrics(
    truth: np.ndarray,
    predicted: np.ndarray,
    *,
    is_eval: np.ndarray,
    label_ids: list[int],
    names: dict[int, str],
) -> dict[str, Any]:
    """평가셋 정확도 · 매크로 F1 · 라벨별(평가셋), 헷갈린 쌍 · 모자람(평가셋 밖 교차 검증 예측)."""
    eval_truth, eval_pred = truth[is_eval], predicted[is_eval]
    board, per_label = label_metrics(
        eval_truth, eval_pred, [names.get(label_id, "—") for label_id in label_ids]
    )
    for item, label_id in zip(per_label, label_ids, strict=True):
        item["label_id"] = label_id
    pool_truth, pool_pred = truth[~is_eval], predicted[~is_eval]
    pairs: Counter[tuple[int, int]] = Counter(
        (int(t), int(p)) for t, p in zip(pool_truth, pool_pred, strict=True) if t != p
    )
    confusions = [
        {
            "label": names.get(label_ids[t], "—"),
            "predicted": names.get(label_ids[p], "—"),
            "count": count,
        }
        for (t, p), count in pairs.most_common(MAX_CONFUSIONS)
    ]
    counts = np.bincount(pool_truth, minlength=len(label_ids)).tolist()
    hits = np.bincount(pool_truth[pool_truth == pool_pred], minlength=len(label_ids)).tolist()
    median = statistics.median(counts) if counts else 0
    lack = []
    for index, label_id in enumerate(label_ids):
        support = counts[index]
        if not support:
            continue
        recall = hits[index] / support
        if recall < LACK_RECALL and support < median:
            lack.append(
                {"label": names.get(label_id, "—"), "count": support, "recall": round(recall, 4)}
            )
    pool_accuracy = float((pool_truth == pool_pred).mean()) if len(pool_truth) else 0.0
    return {
        "accuracy": board[0]["value"],
        "macro_f1": board[-1]["value"],
        "board": board,
        "pool_accuracy": round(pool_accuracy, 4),
        "per_label": per_label,
        "confusions": confusions,
        "lack": lack,
    }
