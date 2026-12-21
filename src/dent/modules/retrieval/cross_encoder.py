"""질문과 원문을 함께 읽는 로컬 BGE 재순위화 모델. 검색을 켠 경우에만 불러온다."""

import math
from pathlib import Path

MAX_TOKENS = 512
BATCH_TOKENS = 2048


class CrossEncoder:
    def __init__(self, folder: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                folder,
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
                dtype=torch.float32 if self.device == "cpu" else torch.float16,
            )
            .eval()
            .to(self.device)
        )
        if self.model.config.num_labels != 1:
            raise ValueError("단일 관련도 점수를 출력하는 재순위화 모델이 필요합니다.")

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        """Return raw relevance logits, with truncation marked for each pair."""
        import torch

        if not pairs:
            return []
        tok = self.tokenizer
        texts = list(dict.fromkeys(item for pair in pairs for item in pair))
        tokens = dict(
            zip(
                texts, tok(texts, add_special_tokens=False, verbose=False)["input_ids"], strict=True
            )
        )
        ids = []
        truncated = []
        for question, body in pairs:
            query, passage = tokens[question], tokens[body]
            # XLM-R pairs use <s> question </s></s> passage </s>.
            # Keep both ends for a long policy with a heading and a closing exception.
            prefix = query[: MAX_TOKENS // 2]
            room = MAX_TOKENS - 4 - len(prefix)
            truncated.append(len(prefix) < len(query) or len(passage) > room)
            if len(passage) > room:
                passage = passage[: room // 2] + passage[-(room - room // 2) :]
            ids.append(
                [
                    tok.bos_token_id,
                    *prefix,
                    tok.eos_token_id,
                    tok.eos_token_id,
                    *passage,
                    tok.eos_token_id,
                ]
            )
        scores = [0.0] * len(ids)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
        with torch.inference_mode():
            start = 0
            while start < len(order):
                size = max(1, min(24, BATCH_TOKENS // len(ids[order[start]])))
                group = order[start : start + size]
                batch = tok.pad(
                    {"input_ids": [ids[i] for i in group]},
                    padding=True,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                )
                values = self.model(**batch.to(self.device)).logits.flatten().float().tolist()
                for i, v in zip(group, values, strict=True):
                    if not math.isfinite(v):
                        raise ValueError("재순위화 모델 점수가 유효하지 않습니다.")
                    scores[i] = v
                start += size
        return list(zip(scores, truncated, strict=True))
