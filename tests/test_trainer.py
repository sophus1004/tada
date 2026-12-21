"""학습 프로세스의 지표, 저장한 검색 버전의 평가와 실제 검색 일치 여부."""

import math

import numpy as np
import pytest

from tada import model_server, trainer
from tada.system import search_inference


def test_ndcg_at_counts_one_answer_group_once():
    # 준비: 문서 1 · 2는 같은 글(묶음 1)이고 1 · 2위, 다른 정답 3은 4위
    grades = {1: 1, 2: 1, 3: 1}
    units = {1: 1, 2: 1, 3: 3}
    ranks = {1: 1, 2: 2, 3: 4}

    # 실행
    folded = trainer.ndcg_at(ranks, grades, units)
    unfolded = trainer.ndcg_at(ranks, grades)

    # 확인: 묶음으로 세면 정답 둘(1위 · 4위), 묶음 없이 세면 정답 셋(1 · 2 · 4위)
    assert folded == (1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert unfolded == (1 + 1 / math.log2(3) + 1 / math.log2(5)) / ideal


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_saved_embedding_reproduces_evaluation_in_search(tmp_path, pooling):
    """작은 모델로 실제 학습하고, 평가 질의를 하나씩 또는 함께 검색해 같은 순위가 나오는지 본다."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    base = tmp_path / "base"
    terms = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "질문", "본문"]
    vocab = {term: i for i, term in enumerate(terms + [str(i) for i in range(16)])}
    tokenizer = transformers.BertTokenizer(vocab=vocab, do_lower_case=False)
    tokenizer.save_pretrained(base)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = transformers.BertModel(
            transformers.BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
            )
        )
        model.save_pretrained(base)
        texts = ["질문 2", "질문 1 2 3 4 5 6 7", "질문 10"]
        docs = [f"본문 {i}" for i in range(16)]
        ids = [101 + i for i in range(len(docs))]
        rows = [{"text": text, "grades": {str(i): 1 for i in range(len(docs))}} for text in texts]
        spec = {
            "task": "embedding",
            "base": str(base),
            "device": "cpu",
            "pooling": pooling,
            "query_max_len": 6,
            "doc_max_len": 8,
            "documents": docs,
            "document_ids": ids,
            "eval": rows,
            "batch": 2,
            "negatives": 1,
            "epochs": 1,
            "lr": 1e-5,
            "train": [{"text": "질문 0", "pos": [0]}, {"text": "질문 1", "pos": [1]}],
        }
        result = trainer.train(spec, out_dir=tmp_path)

    folder = tmp_path / "model"
    assert np.load(folder / trainer.VECTORS_FILE).dtype == np.float32
    service = model_server.Embedder(folder, "cpu", model_server.version_kind(folder))
    batch = service.search(texts, top=10)["rows"]
    assert batch[1]["cut"] == 4
    for text, live, recorded in zip(texts, batch, result["eval"], strict=True):
        assert service.search([text], top=10)["rows"] == [live]
        assert live["hits"] == [[ids[index], score] for index, score in recorded["top"]]
        assert [recorded["ranks"][ids.index(doc)] for doc, _ in live["hits"]] == list(range(1, 11))

    again = trainer.train(
        {
            **spec,
            "base": str(folder),
            "mode": "evaluate",
            "targets": [{"key": "test", "documents": docs, "eval": rows}],
        },
        out_dir=tmp_path,
    )
    assert again["targets"]["test"] == result["eval"]


def test_load_vectors_accepts_older_checkpoints(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "vectors.npy"
    old = np.array([[0.2, 0.8], [0.7, 0.5]], dtype=np.float16)
    np.save(path, old)
    loaded = search_inference.load_vectors(path, "cpu").numpy()
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, old)
