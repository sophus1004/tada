"""검색 가져오기에서 문서 열 이름이 바뀌어도 질문과 판정 및 분할이 보존되는지 확인한다."""

import pytest

from tada.modules.retrieval.importing import parse_row
from tada.modules.retrieval.mapping import suggest_mapping
from tada.modules.retrieval.schemas import FieldMappingCreate
from tada.system.sources import SourceRow


def _read(row):
    suggested = suggest_mapping(list(row))
    return parse_row(
        SourceRow(line=2, values=row, split_name=None),
        mapping=FieldMappingCreate(**suggested.model_dump()),
    )


@pytest.mark.parametrize(
    "body", ["본문", "지문", "내용", "문서", "text", "content", "body", "Document"]
)
def test_question_and_body_import_as_pair(body):
    parsed = _read({"질문": "서울의 강은?", body: "한강", "분할": "test"})
    assert parsed.query == "서울의 강은?"
    assert parsed.split_value == "test"
    assert [(doc.text, score) for doc, score in parsed.judged] == [("한강", 1)]
    assert not parsed.extra


def test_body_with_score_preserves_negative():
    parsed = _read(
        {"질의": "서울의 강은?", "본문": "아마존강", "관련도": "0", "분할": "validation"}
    )
    assert parsed.split_value == "validation"
    assert [(doc.text, score) for doc, score in parsed.judged] == [("아마존강", 0)]


def test_body_with_negative_is_triplet():
    parsed = _read({"질문": "수도", "본문": "서울", "오답1": "대전"})
    assert [(doc.text, score) for doc, score in parsed.judged] == [("서울", 1), ("대전", 0)]


def test_explicit_positive_has_priority_over_body():
    result = suggest_mapping(["query", "본문", "positive"])
    assert result.positive == "positive"
