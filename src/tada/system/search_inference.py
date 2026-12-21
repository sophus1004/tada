"""학습 결과를 다시 재는 과정과 검색 서버에서 같은 입력으로 같은 순위를 내기 위한 계산."""

from pathlib import Path
from typing import Any

import numpy as np


def load_vectors(path: Path, device: str) -> Any:
    """저장한 문서 벡터를 점수 계산 정밀도로 연다. 이전 버전의 float16 파일도 읽는다."""
    import torch

    # CPU는 전체 복사 없이 쓰고, GPU도 한 번 올린 벡터를 매 검색마다 다시 변환하지 않는다.
    vectors = np.load(path, mmap_mode="c", allow_pickle=False)
    return torch.from_numpy(vectors).to(device=device, dtype=torch.float32)


def encode(model: Any, ids: Any, mask: Any, pooling: str) -> Any:
    """문서와 질문에 같은 풀링 및 정규화 규칙을 적용한다."""
    import torch

    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    if pooling == "mean":
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        vectors = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)
    else:
        vectors = hidden[:, 0]
    return torch.nn.functional.normalize(vectors.float(), dim=-1)


def query_scores(model: Any, tokens: list[int], pooling: str, documents: Any) -> Any:
    """질문 하나의 점수. 묶음 크기나 다른 질문에 따른 패딩·행렬 곱 오차로 근소한 순위가 뒤집히지 않게 한다."""
    import torch

    with torch.inference_mode():
        ids = torch.tensor([tokens], dtype=torch.long, device=documents.device)
        query = encode(model, ids, torch.ones_like(ids), pooling)
        return documents.mv(query[0])
