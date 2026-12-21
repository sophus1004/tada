"""학습 프로세스 (python -m dent.trainer <spec.json>): 모델을 이 PC의 장치에서 미세 조정한다.

PyTorch는 여기와 모델 서버에서만 불러온다. 작업 실행기(system/training.run_trainer)가 이 프로세스를 띄우고,
여기는 진행을 한 줄에 JSON 하나로 낸다({"phase", "done", "total", …}). 실패하면 'error: 까닭' 한 줄을 내고 1로 끝난다.
spec의 task가 종류를 정한다: classification(문장 분류, 기본) · embedding(검색 임베딩, 아래 train_embedding).

문장 분류가 하는 일 (spec이 정한다):
1. 폴드마다: 다른 폴드로 학습하고 그 폴드를 검증으로 써서 검증 손실이 나빠지면 멈춘다(조기 종료).
   그 폴드의 예측(교차 검증 예측, OOF)을 모은다. 모델이 틀린 문장을 찾고, 설정 찾기에서 후보를 견주는 데 쓴다.
2. 마지막: 평가셋 밖 모든 줄로, 폴드들이 고른 에폭 수(중간값)만큼 학습하고 평가셋을 예측한다. 모델 파일을 남긴다.
설정 찾기는 folds_to_run(돌 폴드)과 final=false로 몇 폴드만 돌고 마지막 학습 없이 그 폴드의 예측만 돌려준다.
메모리 확인(probe=true)은 가장 긴 문장들로 배치 하나를 PROBE_STEPS걸음 돌려 최대 메모리를 재고, 메모리가 모자라면
실패 대신 {"ok": false}를 돌려준다(부른 쪽이 배치를 줄여 다시 본다).
학습하는 층(unfreeze, 전체면 모든 층)과 분류 머리를 학습하고 임베딩은 얼린다. 학습률은 워밍업 뒤 0까지 선형으로 줄인다.

모델 평가(mode가 predict · evaluate): 학습한 버전(또는 베이스 모델)을 한 번 로드해 대상(targets)마다 예측 · 순위를 내고 끝난다
(프로세스가 끝나면 언로드). 대상마다 {"phase": "target", "key", "done", "total"} 한 줄을 먼저 낸다.
"""

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from dent.system import search_inference
from dent.system.ranking import RANK_AT, answer_ranks, ndcg_at, top_indices

# 결과 파일 이름 (system/training.RESULT_FILE_NAME과 같다)
RESULT_FILE_NAME = "result.json"

# 진행을 내는 간격(학습 걸음 수). 너무 잦으면 작업 기록이 바빠진다.
PROGRESS_EVERY_STEPS = 5

# 학습률 워밍업 몫: 처음 이만큼의 걸음 동안 0에서 정한 학습률까지 올린다(큰 인코더 미세 조정의 흔한 값).
WARMUP_SHARE = 0.06

# 메모리 확인의 걸음 수: 옵티마이저 상태가 처음 걸음에 잡히므로 두 걸음을 돌려 학습 중의 모양을 본다.
PROBE_STEPS = 2

# 학습 종류 (spec의 task)
TASK_EMBEDDING = "embedding"

# 모델 평가의 모드: 분류 예측(predict) · 검색 순위(evaluate). 대상마다 한 번 로드해 잰다
MODE_PREDICT = "predict"
MODE_EVALUATE = "evaluate"

# 분류 예측의 기본 배치 (학습 배치가 없을 때)
PREDICT_BATCH = 32

# 검색 임베딩: 문서 벡터를 계산할 때 한 번에 넣는 글 수(길이가 비슷한 글끼리 묶는다)
ENCODE_BATCH = 32

# 검색 임베딩: 질의 점수를 한 번에 계산할 질의 수(질의 × 문서 점수표가 메모리를 넘지 않게)
SCORE_CHUNK = 256

# 검색 임베딩: 체크포인트 폴더에 남기는 문서 벡터 · 그 문서 번호 · 이 버전의 모양(모델 서버가 읽는다)
VECTORS_FILE = "vectors.npy"
VECTOR_IDS_FILE = "vectors.json"
VERSION_FILE = "dent-version.json"

# 검색 임베딩: 받은 베이스 모델의 풀링 설정(sentence-transformers 폴더 모양, 없으면 첫 토큰)
POOLING_FILE = "1_Pooling/config.json"


def emit(message: dict[str, Any]) -> None:
    """진행 한 줄을 낸다(작업 실행기가 한 줄씩 읽는다)."""
    print(json.dumps(message, ensure_ascii=False), flush=True)


def fail(reason: str) -> int:
    """실패 한 줄을 내고 끝남 코드 1을 돌려준다."""
    print(f"error: {reason}", flush=True)
    return 1


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        return fail("학습 설정 파일을 주세요.")
    spec_path = Path(args[0])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        result = train(spec, out_dir=spec_path.parent)
    except Exception as error:  # noqa: BLE001 - 어떤 오류든 까닭 한 줄로 알린다
        message = str(error)
        if "out of memory" in message.lower():
            return fail(f"장치 메모리가 모자랍니다({spec.get('device')}). 다른 장치를 고르세요.")
        return fail(message.splitlines()[0][:300] if message else type(error).__name__)
    (spec_path.parent / RESULT_FILE_NAME).write_text(json.dumps(result), encoding="utf-8")
    return 0


def train(spec: dict[str, Any], *, out_dir: Path) -> dict[str, Any]:
    """spec대로 학습하고 결과(폴드 예측 · 평가셋 예측 · 곡선 · 에폭 · 시간)를 돌려준다."""
    if spec.get("task") == TASK_EMBEDDING:
        return train_embedding(spec, out_dir=out_dir)
    if spec.get("mode") == MODE_PREDICT:
        return predict_classification(spec)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()

    started = time.monotonic()
    device = str(spec["device"])
    seed = int(spec.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    texts: list[str] = spec["texts"]
    labels: list[int] = spec["labels"]
    split: list[int] = spec["split"]
    folds = int(spec["folds"])
    # 돌 폴드(설정 찾기는 몇 폴드만)와 마지막 학습을 할지
    folds_to_run = [int(fold) for fold in spec.get("folds_to_run") or range(folds)]
    is_final = bool(spec.get("final", True))
    num_labels = int(spec["num_labels"])
    base = spec["base"]

    emit({"phase": "load", "done": 0, "total": 1})
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    encoded = tokenizer(texts, truncation=True, max_length=int(spec["max_len"]))["input_ids"]

    pool = [i for i, part in enumerate(split) if part >= 0]
    eval_rows = [i for i, part in enumerate(split) if part < 0]
    batch_size = int(spec["batch"])
    max_epochs = int(spec["epochs"])
    fold_steps = [
        math.ceil(sum(1 for i in pool if split[i] != fold) / batch_size) for fold in range(folds)
    ]
    final_steps_per_epoch = math.ceil(len(pool) / batch_size)
    # 진행 분모: 도는 폴드마다 최대 에폭 + 마지막 학습 최대 에폭 (조기 종료하면 그만큼 뺀다)
    total_steps = max_epochs * (
        sum(fold_steps[fold] for fold in folds_to_run) + (final_steps_per_epoch if is_final else 0)
    )
    state = {"done": 0, "total": total_steps}
    # 학습하는 동안 장치가 가장 많이 쓴 메모리(바이트). 메모리 어림을 실제 값으로 맞추려고 결과에 싣는다.
    peak = {"bytes": 0}

    def note_memory() -> None:
        if device == "mps":
            used = int(torch.mps.driver_allocated_memory())
        elif device.startswith("cuda"):
            used = int(torch.cuda.max_memory_allocated(device))
        else:
            used = 0
        peak["bytes"] = max(peak["bytes"], used)

    def new_model() -> Any:
        model = AutoModelForSequenceClassification.from_pretrained(
            base,
            num_labels=num_labels,
            local_files_only=True,
            # Apple GPU의 빠른 어텐션은 드롭아웃을 받지 않아 거기서만 어텐션 드롭아웃을 끈다(다른 드롭아웃은 그대로).
            **({"attention_probs_dropout_prob": 0.0} if device == "mps" else {}),
        )
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False
        layers = model.base_model.encoder.layer
        for layer in layers[len(layers) - int(spec["unfreeze"]) :]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        # BERT 계열은 풀러(첫 토큰 → 분류기 앞 층)를 거쳐 분류하므로 풀러도 학습한다(XLM-R 분류 모델에는 없다).
        pooler = getattr(model.base_model, "pooler", None)
        if pooler is not None:
            for parameter in pooler.parameters():
                parameter.requires_grad = True
        return model.to(device)

    def batches(rows: list[int], *, shuffle: bool) -> list[list[int]]:
        order = list(rows)
        if shuffle:
            random.shuffle(order)
        else:
            # 예측은 길이가 비슷한 줄끼리 묶어 패딩을 줄인다.
            order.sort(key=lambda i: len(encoded[i]))
        size = batch_size if shuffle else PREDICT_BATCH
        return [order[start : start + size] for start in range(0, len(order), size)]

    def tensors(rows: list[int]) -> tuple[Any, Any]:
        padded = tokenizer.pad({"input_ids": [encoded[i] for i in rows]}, return_tensors="pt")
        return padded["input_ids"].to(device), padded["attention_mask"].to(device)

    def run_epoch(model: Any, optimizer: Any, scheduler: Any, rows: list[int], phase: str) -> float:
        model.train()
        total = 0.0
        count = 0
        for batch in batches(rows, shuffle=True):
            ids, mask = tensors(batch)
            target = torch.tensor([labels[i] for i in batch], device=device)
            output = model(input_ids=ids, attention_mask=mask, labels=target)
            optimizer.zero_grad()
            output.loss.backward()
            optimizer.step()
            scheduler.step()
            note_memory()
            total += float(output.loss.item()) * len(batch)
            count += len(batch)
            state["done"] += 1
            if state["done"] % PROGRESS_EVERY_STEPS == 0:
                emit({"phase": phase, "done": state["done"], "total": state["total"]})
        return total / max(count, 1)

    def predict(model: Any, rows: list[int]) -> tuple[dict[int, list[float]], float]:
        model.eval()
        probabilities: dict[int, list[float]] = {}
        loss_sum = 0.0
        with torch.inference_mode():
            for batch in batches(rows, shuffle=False):
                ids, mask = tensors(batch)
                logits = model(input_ids=ids, attention_mask=mask).logits.float()
                target = torch.tensor([labels[i] for i in batch], device=device)
                loss_sum += float(
                    torch.nn.functional.cross_entropy(logits, target, reduction="sum")
                )
                for i, row in zip(batch, torch.softmax(logits, dim=-1).cpu().tolist(), strict=True):
                    probabilities[i] = [round(value, 5) for value in row]
        return probabilities, loss_sum / max(len(rows), 1)

    def optimizer_for(model: Any) -> Any:
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(trainable, lr=float(spec["lr"]), weight_decay=0.01)

    def schedule_for(optimizer: Any, steps_per_epoch: int) -> Any:
        """워밍업 뒤 최대 에폭 끝에서 0이 되게 선형으로 줄이는 학습률 일정.

        마지막 학습도 최대 에폭 기준으로 줄여, 폴드들이 고른 에폭에서 폴드와 같은 학습률을 지나게 한다.
        """
        total = max(1, max_epochs * steps_per_epoch)
        warmup = max(1, math.ceil(total * WARMUP_SHARE))

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return max(0.0, (total - step) / max(1, total - warmup))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def clear_cache() -> None:
        if device == "mps":
            torch.mps.empty_cache()
        elif device.startswith("cuda"):
            torch.cuda.empty_cache()

    if spec.get("probe"):
        return probe(
            spec,
            model_of=new_model,
            optimizer_of=optimizer_for,
            tensors=tensors,
            pool=pool,
            labels=labels,
            encoded=encoded,
            batch_size=batch_size,
            device=device,
            note_memory=note_memory,
            peak=peak,
            started=started,
        )

    oof: dict[int, list[float]] = {}
    best_epochs: list[int] = []
    curve: dict[str, list[float]] = {"train": [], "valid": []}
    patience = int(spec.get("patience", 1))
    fold_losses: list[float] = []
    for fold in folds_to_run:
        train_rows = [i for i in pool if split[i] != fold]
        valid_rows = [i for i in pool if split[i] == fold]
        model = new_model()
        optimizer = optimizer_for(model)
        scheduler = schedule_for(optimizer, fold_steps[fold])
        best_loss = math.inf
        best_probs: dict[int, list[float]] = {}
        best_epoch = 1
        bad = 0
        for epoch in range(1, max_epochs + 1):
            train_loss = run_epoch(
                model, optimizer, scheduler, train_rows, f"fold {fold + 1}/{folds}"
            )
            probs, valid_loss = predict(model, valid_rows)
            if fold == folds_to_run[0]:
                curve["train"].append(round(train_loss, 4))
                curve["valid"].append(round(valid_loss, 4))
            if valid_loss < best_loss:
                best_loss, best_probs, best_epoch, bad = valid_loss, probs, epoch, 0
            else:
                bad += 1
                if bad > patience:
                    # 남은 에폭의 걸음은 하지 않으므로 진행 분모에서 뺀다.
                    state["total"] -= (max_epochs - epoch) * fold_steps[fold]
                    break
        oof.update(best_probs)
        best_epochs.append(best_epoch)
        fold_losses.append(round(best_loss, 4))
        del model, scheduler, optimizer
        clear_cache()

    if not is_final:
        # 설정 찾기: 돈 폴드의 예측 · 에폭 · 검증 손실만 돌려준다.
        emit({"phase": "done", "done": state["total"], "total": state["total"]})
        return {
            "probabilities": [oof.get(i) for i in range(len(texts))],
            "best_epochs": best_epochs,
            "fold_losses": fold_losses,
            "seconds": round(time.monotonic() - started, 1),
            "peak_bytes": peak["bytes"],
        }

    final_epochs = max(1, round(statistics.median(best_epochs))) if best_epochs else max_epochs
    state["total"] -= (max_epochs - final_epochs) * final_steps_per_epoch
    model = new_model()
    optimizer = optimizer_for(model)
    scheduler = schedule_for(optimizer, final_steps_per_epoch)
    train_accuracy_rows = pool
    for _epoch in range(final_epochs):
        run_epoch(model, optimizer, scheduler, pool, "final")
    eval_probs, eval_loss = predict(model, eval_rows) if eval_rows else ({}, 0.0)
    train_probs, _ = predict(model, train_accuracy_rows)
    train_correct = sum(
        1
        for i, row in train_probs.items()
        if max(range(num_labels), key=row.__getitem__) == labels[i]
    )
    if spec.get("save_model", True):
        # 반 정밀도로 남겨 파일을 절반으로 줄인다(분류 예측에는 차이가 없다).
        target = out_dir / "model"
        model.to(torch.float16).save_pretrained(target)
        tokenizer.save_pretrained(target)
    del model, scheduler, optimizer
    clear_cache()
    emit({"phase": "done", "done": state["total"], "total": state["total"]})
    probabilities = [oof.get(i) or eval_probs.get(i) for i in range(len(texts))]
    return {
        "probabilities": probabilities,
        "curve": curve,
        "best_epochs": best_epochs,
        "final_epochs": final_epochs,
        "eval_loss": round(eval_loss, 4),
        "train_accuracy": round(train_correct / max(len(train_accuracy_rows), 1), 4),
        "seconds": round(time.monotonic() - started, 1),
        "peak_bytes": peak["bytes"],
    }


def predict_classification(spec: dict[str, Any]) -> dict[str, Any]:
    """학습한 분류 버전을 한 번 로드해 대상마다 문장의 라벨 확률(모델 출력 차례)을 낸다(모델 평가).

    spec: base(버전 폴더) · device · max_len · batch · targets([{key, texts}]).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
    started = time.monotonic()
    device = str(spec["device"])
    folder = spec["base"]
    max_len = int(spec["max_len"])
    batch_size = int(spec.get("batch") or PREDICT_BATCH)
    targets: list[dict[str, Any]] = spec.get("targets") or []
    peak = {"bytes": 0}

    emit({"phase": "load", "done": 0, "total": 1})
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    kwargs: dict[str, Any] = {}
    if device != "cpu":
        # 버전은 반 정밀도로 저장했다(로드한 버전과 같은 값). CPU는 반 정밀도가 느려 풀어 쓴다.
        kwargs["dtype"] = torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, **kwargs
    ).to(device)
    model.eval()
    found: dict[str, list[list[float]]] = {}
    for number, target in enumerate(targets):
        emit({"phase": "target", "key": target["key"], "done": number, "total": len(targets)})
        texts: list[str] = target["texts"]
        ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"] if texts else []
        # 길이가 비슷한 문장끼리 묶어 패딩을 줄인다
        order = sorted(range(len(ids)), key=lambda index: len(ids[index]))
        probabilities: list[list[float]] = [[] for _ in ids]
        steps = math.ceil(len(order) / batch_size)
        with torch.inference_mode():
            for count, start in enumerate(range(0, len(order), batch_size), start=1):
                rows = order[start : start + batch_size]
                padded = tokenizer.pad(
                    {"input_ids": [ids[index] for index in rows]}, return_tensors="pt"
                )
                logits = model(
                    input_ids=padded["input_ids"].to(device),
                    attention_mask=padded["attention_mask"].to(device),
                ).logits.float()
                for index, row in zip(
                    rows, torch.softmax(logits, dim=-1).cpu().tolist(), strict=True
                ):
                    probabilities[index] = [round(value, 5) for value in row]
                if count % PROGRESS_EVERY_STEPS == 0 or count == steps:
                    emit({"phase": "predict", "done": count, "total": steps})
        found[target["key"]] = probabilities
        if device == "mps":
            peak["bytes"] = max(peak["bytes"], int(torch.mps.driver_allocated_memory()))
        elif device.startswith("cuda"):
            peak["bytes"] = max(peak["bytes"], int(torch.cuda.max_memory_allocated(device)))
    del model
    emit({"phase": "done", "done": 1, "total": 1})
    return {
        "targets": found,
        "seconds": round(time.monotonic() - started, 1),
        "peak_bytes": peak["bytes"],
    }


def probe(
    spec: dict[str, Any],
    *,
    model_of: Any,
    optimizer_of: Any,
    tensors: Any,
    pool: list[int],
    labels: list[int],
    encoded: list[list[int]],
    batch_size: int,
    device: str,
    note_memory: Any,
    peak: dict[str, int],
    started: float,
) -> dict[str, Any]:
    """메모리 확인: 가장 긴 batch_size개 문장(최대 길이로 잘린 채)으로 PROBE_STEPS걸음 학습해 최대 메모리를 잰다.

    배치는 늘 그 안에서 가장 긴 줄에 맞춰 채워지므로, 가장 긴 문장들의 배치가 학습 중 가장 큰 배치다.
    메모리가 모자라면 {"ok": false}를 돌려준다(다른 오류는 그대로 던진다).
    """
    import torch

    rows = sorted(pool, key=lambda index: len(encoded[index]), reverse=True)[:batch_size]
    emit({"phase": "probe", "done": 0, "total": PROBE_STEPS})
    model = model_of()
    optimizer = optimizer_of(model)
    model.train()
    try:
        for step in range(1, PROBE_STEPS + 1):
            ids, mask = tensors(rows)
            target = torch.tensor([labels[index] for index in rows], device=device)
            output = model(input_ids=ids, attention_mask=mask, labels=target)
            optimizer.zero_grad()
            output.loss.backward()
            optimizer.step()
            note_memory()
            emit({"phase": "probe", "done": step, "total": PROBE_STEPS})
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        return {
            "ok": False,
            "peak_bytes": peak["bytes"],
            "tokens": max((len(encoded[index]) for index in rows), default=0),
            "seconds": round(time.monotonic() - started, 1),
        }
    return {
        "ok": True,
        "peak_bytes": peak["bytes"],
        "tokens": max((len(encoded[index]) for index in rows), default=0),
        "seconds": round(time.monotonic() - started, 1),
    }


# ---------- 검색 임베딩 ----------


def pooling_of(folder: Path) -> str:
    """베이스 모델의 풀링: sentence-transformers 풀링 설정이 평균이면 mean, 아니면(없으면) 첫 토큰 cls."""
    config = folder / POOLING_FILE
    if config.is_file():
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except ValueError:
            return "cls"
        if data.get("pooling_mode_mean_tokens") and not data.get("pooling_mode_cls_token"):
            return "mean"
    return "cls"


def train_embedding(spec: dict[str, Any], *, out_dir: Path) -> dict[str, Any]:
    """검색 임베딩(바이 인코더)을 대조 학습한다. mode: train(학습 · 평가 · 저장) · eval(학습 없이 평가) · probe(메모리 확인).

    spec: base(베이스 모델 폴더) · device · documents(문서 글, 차례가 번호) · document_ids(저장할 문서 번호)
    · train([{text, pos, neg, skip}]: 정답 · 오답 · 무작위 오답에서 뺄 문서의 차례)
    · dev · eval([{text, grades: {차례: 등급}, units: {차례: 정답 묶음}}])
    · query_max_len · doc_max_len · batch · negatives · epochs · lr · temperature · pooling · checkpointing · seed.
    손실은 InfoNCE: 질의마다 정답 하나를 같은 배치의 모든 문서(자기 오답 + 다른 질의의 정답 · 오답) 가운데서 고른다.
    다른 질의의 문서가 이 질의의 정답이면 오답으로 세지 않는다(같은 정답을 가진 질의가 한 배치에 들 때).
    단어 임베딩은 얼리고(분류와 같음, 옵티마이저 메모리를 크게 줄인다) 나머지 모든 층을 학습한다.
    """
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
    started = time.monotonic()
    device = str(spec["device"])
    seed = int(spec.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    base = Path(spec["base"])
    mode = str(spec.get("mode", "train"))
    documents: list[str] = spec.get("documents") or []
    train_rows: list[dict[str, Any]] = spec.get("train") or []
    dev_rows: list[dict[str, Any]] = spec.get("dev") or []
    eval_rows: list[dict[str, Any]] = spec.get("eval") or []
    query_max_len = int(spec["query_max_len"])
    doc_max_len = int(spec["doc_max_len"])
    batch_size = int(spec.get("batch", 8))
    negatives = int(spec.get("negatives", 7))
    epochs = int(spec.get("epochs", 1))
    temperature = float(spec.get("temperature", 0.02))
    pooling = str(spec.get("pooling") or pooling_of(base))
    peak = {"bytes": 0}

    emit({"phase": "load", "done": 0, "total": 1})
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)

    def tokenize(texts: list[str], max_len: int) -> list[list[int]]:
        if not texts:
            return []
        return tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]

    doc_tokens = tokenize(documents, doc_max_len)
    train_tokens = tokenize([row["text"] for row in train_rows], query_max_len)
    dev_tokens = tokenize([row["text"] for row in dev_rows], query_max_len)
    eval_tokens = tokenize([row["text"] for row in eval_rows], query_max_len)

    def note_memory() -> None:
        if device == "mps":
            used = int(torch.mps.driver_allocated_memory())
        elif device.startswith("cuda"):
            used = int(torch.cuda.max_memory_allocated(device))
        else:
            used = 0
        peak["bytes"] = max(peak["bytes"], used)

    from dent import fact_lora

    lora = spec.get("method") == "fact_lora_v1"
    layers = {}

    def load_model(folder: Path, *, for_training: bool) -> Any:
        kwargs: dict[str, Any] = {}
        if device == "mps":
            # Apple GPU의 빠른 어텐션은 드롭아웃을 받지 않아 어텐션 드롭아웃만 끈다(분류와 같음).
            kwargs["attention_probs_dropout_prob"] = 0.0
        if not for_training:
            kwargs["dtype"] = torch.float32 if device == "cpu" else torch.float16
        model = AutoModel.from_pretrained(folder, local_files_only=True, **kwargs)
        if for_training:
            if lora:
                layers.update(fact_lora.attach(model))
            for parameter in model.embeddings.parameters():
                parameter.requires_grad = False
            if spec.get("checkpointing", True):
                # 층마다 활성값을 다시 계산해 메모리를 크게 줄인다(문서 수십 개 × 수백 토큰이 한 걸음에 든다).
                # 임베딩을 얼렸으므로 재진입 없는 방식이어야 기울기가 흐른다.
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        return model.to(device)

    def forward(model: Any, ids: list[list[int]]) -> Any:
        padded = tokenizer.pad({"input_ids": ids}, return_tensors="pt")
        return search_inference.encode(
            model, padded["input_ids"].to(device), padded["attention_mask"].to(device), pooling
        )

    def encode_all(model: Any, ids: list[list[int]], phase: str) -> Any:
        """글들의 벡터(CPU float32, 차례 그대로). 길이가 비슷한 글끼리 묶어 패딩을 줄인다."""
        model.eval()
        order = sorted(range(len(ids)), key=lambda index: len(ids[index]))
        matrix = None
        batches = range(0, len(order), ENCODE_BATCH)
        with torch.inference_mode():
            for count, start in enumerate(batches, start=1):
                rows = order[start : start + ENCODE_BATCH]
                vectors = forward(model, [ids[index] for index in rows]).cpu()
                if matrix is None:
                    matrix = vectors.new_empty((len(ids), vectors.shape[1]))
                matrix[rows] = vectors
                if count % PROGRESS_EVERY_STEPS == 0:
                    emit({"phase": phase, "done": count, "total": len(batches)})
        note_memory()
        if matrix is None:
            raise ValueError("벡터로 변환할 입력이 없습니다.")
        return matrix

    def ranked(line: np.ndarray, row: dict[str, Any]) -> dict[str, Any]:
        top = top_indices(line, RANK_AT)
        return {
            "top": [[i, round(float(line[i]), 4)] for i in top],
            "ranks": answer_ranks(line, map(int, row["grades"])),
        }

    def evaluate(
        model: Any, rows: list[dict[str, Any]], tokens: list[list[int]], matrix: Any
    ) -> list:
        """최종 평가에서는 '써 보기'와 동일하게 질문별로 검색한다."""
        model.eval()
        results = []
        for count, (row, ids) in enumerate(zip(rows, tokens, strict=True), start=1):
            scores = search_inference.query_scores(model, ids, pooling, matrix)
            results.append(ranked(scores.cpu().numpy(), row))
            if count % PROGRESS_EVERY_STEPS == 0:
                emit({"phase": "queries", "done": count, "total": len(rows)})
        note_memory()
        return results

    def mean_ndcg(results: list[dict[str, Any]], rows: list[dict[str, Any]]) -> float:
        values = [
            ndcg_at(
                result["ranks"],
                {int(k): int(v) for k, v in row["grades"].items()},
                {int(k): int(v) for k, v in (row.get("units") or {}).items()},
            )
            for result, row in zip(results, rows, strict=True)
        ]
        return round(sum(values) / len(values), 4) if values else 0.0

    def excluded_documents(row: dict[str, Any]) -> set[int]:
        # 다른 질의의 정답이나 오답으로 들어온 중복 문서도 손실에서 제외한다.
        return set(row["pos"]) | set(row.get("skip", ()))

    def sample_negatives(row: dict[str, Any]) -> list[int]:
        """오답 negatives개: 오답 목록에서 고르고, 모자라면 정답 · 뺄 문서가 아닌 문서에서 무작위로 채운다."""
        skip = excluded_documents(row)
        listed = list(dict.fromkeys(i for i in row.get("neg", []) if i not in skip))
        chosen = random.sample(listed, negatives) if len(listed) > negatives else listed
        skip |= set(chosen)
        tries = 0
        # 문서가 많으면 목록을 만들지 않고 뽑아 보며 거른다(문서 수십만에서도 빠르게).
        while len(chosen) < negatives and tries < negatives * 50 and len(skip) < len(documents):
            tries += 1
            index = random.randrange(len(documents))
            if index not in skip:
                chosen.append(index)
                skip.add(index)
        return chosen

    def batch_loss(model: Any, picks: list[tuple[list[int], int, list[int], set[int]]]) -> Any:
        """배치 하나의 InfoNCE 손실. picks: (질의 토큰, 정답 차례, 오답 차례들, 정답과 중복 문서 차례)."""
        passages: list[int] = []
        targets: list[int] = []
        for _query, positive, negative, _positives in picks:
            targets.append(len(passages))
            passages.append(positive)
            passages.extend(negative)
        query_vectors = forward(model, [query for query, _p, _n, _a in picks])
        passage_vectors = forward(model, [doc_tokens[index] for index in passages])
        scores = query_vectors @ passage_vectors.T / temperature
        blocked = torch.zeros(scores.shape, dtype=torch.bool)
        for row, (_query, _positive, _negative, positives) in enumerate(picks):
            for column, document in enumerate(passages):
                if document in positives and column != targets[row]:
                    blocked[row, column] = True
        scores = scores.masked_fill(blocked.to(device), float("-inf"))
        return torch.nn.functional.cross_entropy(scores, torch.tensor(targets, device=device))

    def picks_of(rows: list[int]) -> list[tuple[list[int], int, list[int], set[int]]]:
        picks = []
        for index in rows:
            row = train_rows[index]
            positives = {int(document) for document in row["pos"]}
            picks.append(
                (
                    train_tokens[index],
                    random.choice(sorted(positives)),
                    sample_negatives(row),
                    excluded_documents(row),
                )
            )
        return picks

    def multi_loss(model, rows):
        chosen = []
        excluded = []
        targets = []
        for i in rows:
            row = train_rows[i]
            weights = {int(k): v for k, v in row["grades"].items()}
            positives = sorted(weights)
            if len(positives) > fact_lora.MAX_POSITIVES:
                positives = random.sample(positives, fact_lora.MAX_POSITIVES)
            chosen.extend(positives)
            chosen.extend(sample_negatives(row))
            excluded.append(excluded_documents(row))
            targets.append(weights)
        passages = list(dict.fromkeys(chosen))
        queries = forward(model, [train_tokens[i] for i in rows])
        docs = forward(model, [doc_tokens[i] for i in passages])
        return fact_lora.loss(queries @ docs.T / temperature, passages, targets, excluded)

    def save(model: Any, target: Path) -> None:
        if lora:
            fact_lora.save(model, target, layers, base.name)
            tokenizer.save_pretrained(target)
            return
        # 반 정밀도로 남겨 파일을 절반으로 줄인다(분류 버전과 같음).
        half = {key: value.detach().to(torch.float16) for key, value in model.state_dict().items()}
        model.save_pretrained(target, state_dict=half)
        tokenizer.save_pretrained(target)

    def clear_cache() -> None:
        if device == "mps":
            torch.mps.empty_cache()
        elif device.startswith("cuda"):
            torch.cuda.empty_cache()

    if mode == "probe":
        return _probe_embedding(
            load_model=lambda: load_model(base, for_training=True),
            batch_loss=batch_loss,
            train_tokens=train_tokens,
            doc_tokens=doc_tokens,
            batch_size=batch_size,
            negatives=negatives
            + (
                min(fact_lora.MAX_POSITIVES, max(len(r["pos"]) for r in train_rows)) - 1
                if lora
                else 0
            ),
            lr=float(spec["lr"]),
            note_memory=note_memory,
            peak=peak,
            started=started,
        )

    if mode == MODE_EVALUATE:
        # 모델 평가: 한 번 로드해 대상마다 그 코퍼스의 문서 벡터를 계산하고 질의 순위를 낸다
        targets: list[dict[str, Any]] = spec.get("targets") or []
        model = load_model(base, for_training=False)
        found: dict[str, Any] = {}
        previous_documents = None
        matrix = None
        for number, target in enumerate(targets):
            emit({"phase": "target", "key": target["key"], "done": number, "total": len(targets)})
            if target["documents"] != previous_documents:
                # 같은 코퍼스의 연속된 분할은 한 번만 인코딩한다. 이전 행렬은 먼저 놓는다.
                matrix = None
                previous_documents = target["documents"]
                matrix = encode_all(
                    model, tokenize(previous_documents, doc_max_len), "documents"
                ).to(device)
            rows = target["eval"]
            tokens = tokenize([row["text"] for row in rows], query_max_len)
            found[target["key"]] = evaluate(model, rows, tokens, matrix)
        del matrix, model
        clear_cache()
        emit({"phase": "done", "done": 1, "total": 1})
        return {
            "targets": found,
            "pooling": pooling,
            "seconds": round(time.monotonic() - started, 1),
            "peak_bytes": peak["bytes"],
        }

    if mode == "eval":
        model = load_model(base, for_training=False)
        matrix = encode_all(model, doc_tokens, "documents").to(device)
        results = evaluate(model, eval_rows, eval_tokens, matrix)
        del model
        clear_cache()
        emit({"phase": "done", "done": 1, "total": 1})
        return {
            "eval": results,
            "pooling": pooling,
            "seconds": round(time.monotonic() - started, 1),
            "peak_bytes": peak["bytes"],
        }

    model = load_model(base, for_training=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(spec["lr"]), weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_rows) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup = max(1, math.ceil(total_steps * WARMUP_SHARE))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def dev_score(model: Any) -> float | None:
        if not dev_rows:
            return None
        # 에폭마다 반복하는 검증에서는 최적 에폭 후보를 빠르게 고르기 위해 묶어서 계산한다.
        matrix = encode_all(model, doc_tokens, "dev")
        queries = encode_all(model, dev_tokens, "queries")
        results = []
        for start in range(0, len(dev_rows), SCORE_CHUNK):
            scores = queries[start : start + SCORE_CHUNK] @ matrix.T
            for offset, line in enumerate(scores):
                results.append(ranked(line.numpy(), dev_rows[start + offset]))
        return mean_ndcg(results, dev_rows)

    def dev_loss(model: Any) -> float | None:
        """검증 질의의 InfoNCE 손실(학습 손실과 같은 계산, 오답은 늘 같은 시드으로 고른다)."""
        if not dev_rows:
            return None
        saved = random.getstate()
        random.seed(seed + 1)
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for start in range(0, len(dev_rows), batch_size):
                picks = []
                for index in range(start, min(start + batch_size, len(dev_rows))):
                    row = dev_rows[index]
                    positives = {int(document) for document in row["pos"]}
                    picks.append(
                        (
                            dev_tokens[index],
                            min(positives),
                            sample_negatives(row),
                            excluded_documents(row),
                        )
                    )
                total += float(batch_loss(model, picks)) * len(picks)
        random.setstate(saved)
        return round(total / len(dev_rows), 4)

    # 에폭마다 학습 손실 · 검증 손실(리더보드의 에폭 그림) · 검증 nDCG@10(처음 값 + 에폭마다, 가장 좋은 에폭을 고른다)
    curve: dict[str, list[float | None]] = {"train": [], "valid": []}
    ndcg: list[float | None] = [dev_score(model)]
    target = out_dir / "model"
    best_score = -1.0
    best_epoch = 0
    done = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            loss = (
                multi_loss(model, batch_indices)
                if lora
                else batch_loss(model, picks_of(batch_indices))
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            note_memory()
            loss_sum += float(loss.item())
            done += 1
            if done % PROGRESS_EVERY_STEPS == 0 or done == total_steps:
                emit({"phase": "train", "epoch": epoch, "done": done, "total": total_steps})
        curve["train"].append(round(loss_sum / steps_per_epoch, 4))
        curve["valid"].append(dev_loss(model))
        score = dev_score(model)
        ndcg.append(score)
        # 검증 질의가 없으면 마지막 에폭을 남긴다.
        if score is None or score > best_score:
            best_score, best_epoch = (score if score is not None else best_score), epoch
            save(model, target)
    del model, scheduler, optimizer, trainable
    layers.clear()
    clear_cache()

    # 먼저 저장하고 검색 서버와 같은 방식으로 다시 읽는다. 정규화한 문서 벡터는
    # float16으로 줄이면 길이가 달라져 비슷한 문서끼리 순위가 뒤바뀔 수 있다.
    served = load_model(target, for_training=False)
    vector_path = target / VECTORS_FILE
    np.save(vector_path, encode_all(served, doc_tokens, "documents").numpy())
    matrix = search_inference.load_vectors(vector_path, device)
    results = evaluate(served, eval_rows, eval_tokens, matrix)
    del matrix, served
    clear_cache()
    ids = [int(value) for value in spec.get("document_ids") or range(len(documents))]
    (target / VECTOR_IDS_FILE).write_text(json.dumps(ids), encoding="utf-8")
    version = {
        "task": TASK_EMBEDDING,
        "method": spec.get("method", "standard"),
        "pooling": pooling,
        "query_max_len": query_max_len,
        "doc_max_len": doc_max_len,
        "documents": len(documents),
    }
    (target / VERSION_FILE).write_text(json.dumps(version), encoding="utf-8")
    emit({"phase": "done", "done": total_steps, "total": total_steps})
    return {
        "curve": curve,
        "ndcg": ndcg,
        "best_epoch": best_epoch,
        "eval": results,
        "pooling": pooling,
        "steps": total_steps,
        "seconds": round(time.monotonic() - started, 1),
        "peak_bytes": peak["bytes"],
    }


def _probe_embedding(
    *,
    load_model: Any,
    batch_loss: Any,
    train_tokens: list[list[int]],
    doc_tokens: list[list[int]],
    batch_size: int,
    negatives: int,
    lr: float,
    note_memory: Any,
    peak: dict[str, int],
    started: float,
) -> dict[str, Any]:
    """메모리 확인: 가장 긴 질의 batch_size개와 가장 긴 문서들로 PROBE_STEPS걸음 학습해 최대 메모리를 잰다.

    한 걸음에 드는 문서는 질의마다 정답 1 + 오답 negatives개라, 가장 긴 문서들로 채운 배치가 학습 중 가장 큰 배치다.
    메모리가 모자라면 {"ok": false}를 돌려준다(부른 쪽이 배치를 줄여 다시 본다).
    """
    import torch

    queries = sorted(range(len(train_tokens)), key=lambda i: len(train_tokens[i]), reverse=True)
    longest = sorted(range(len(doc_tokens)), key=lambda i: len(doc_tokens[i]), reverse=True)
    per_query = 1 + negatives
    picks = []
    for slot, query in enumerate(queries[:batch_size]):
        chosen = [
            longest[(slot * per_query + offset) % len(longest)] for offset in range(per_query)
        ]
        picks.append((train_tokens[query], chosen[0], chosen[1:], {chosen[0]}))
    emit({"phase": "probe", "done": 0, "total": PROBE_STEPS})
    model = load_model()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    model.train()
    tokens = max((len(doc_tokens[index]) for index in longest[:1]), default=0)
    try:
        for step in range(1, PROBE_STEPS + 1):
            loss = batch_loss(model, picks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            note_memory()
            emit({"phase": "probe", "done": step, "total": PROBE_STEPS})
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        return {
            "ok": False,
            "peak_bytes": peak["bytes"],
            "tokens": tokens,
            "seconds": round(time.monotonic() - started, 1),
        }
    return {
        "ok": True,
        "peak_bytes": peak["bytes"],
        "tokens": tokens,
        "seconds": round(time.monotonic() - started, 1),
    }


if __name__ == "__main__":
    raise SystemExit(main())
