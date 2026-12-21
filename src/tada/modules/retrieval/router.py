"""검색 모듈 API (/api/v1/retrieval). 요청을 받아 service에 넘기고, 결과를 응답 모양으로 바꿔 돌려준다.

파일 올리기 · 허깅페이스 미리 보기 · 가져오기 기록 · 작업 · 에이전트 실행 · 내보낸 파일은 시스템 API가 맡는다.
도메인 예외는 잡지 않는다. api/error_handlers.py가 상태 코드로 바꾼다.
"""

from collections import Counter
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.retrieval import comparing as comparing_service
from tada.modules.retrieval import (
    edits,
    fact_queries,
    helper_changes,
    knowledge,
    knowledge_review,
    topic_split,
)
from tada.modules.retrieval import evaluating as evaluating_service
from tada.modules.retrieval import examples as examples_service
from tada.modules.retrieval import exporting as exporting_service
from tada.modules.retrieval import generation as generation_service
from tada.modules.retrieval import helper as helper_service
from tada.modules.retrieval import mapping as mapping_service
from tada.modules.retrieval import mining as mining_service
from tada.modules.retrieval import model_evals as model_evals_service
from tada.modules.retrieval import origins as origins_service
from tada.modules.retrieval import overview as overview_service
from tada.modules.retrieval import preview as preview_service
from tada.modules.retrieval import records as records_service
from tada.modules.retrieval import repeats as repeats_service
from tada.modules.retrieval import semantic as semantic_service
from tada.modules.retrieval import service as retrieval_service
from tada.modules.retrieval import splitting as splitting_service
from tada.modules.retrieval import suggestions as suggestions_service
from tada.modules.retrieval import training as training_service
from tada.modules.retrieval.models import EvalRun, ItemKind, QuerySource, SuggestionKind
from tada.modules.retrieval.schemas import (
    CHUNK_OVERLAP_RANGE,
    MAX_TOKENS_RANGE,
    QUERIES_PER_CHUNK_RANGE,
    AnalysisRead,
    AnalysisStateRead,
    AnswerQueryPageRead,
    AnswerQueryRead,
    AnswerShapeName,
    BaseScoreRead,
    ChangedRead,
    DatasetRead,
    DatasetSummaryRead,
    DocumentBulkUpdate,
    DocumentDetailRead,
    DocumentLayersRead,
    DocumentOriginalRead,
    DocumentPageRead,
    DocumentProblem,
    DocumentRead,
    DocumentSplitPreviewRead,
    DocumentUpdate,
    DocumentUse,
    EvalFoundRead,
    EvalHitRead,
    EvalKindRead,
    EvalPreviewCreate,
    EvalPreviewRead,
    EvalResultDetailRead,
    EvalResultPageRead,
    EvalResultRead,
    EvalRunCreate,
    EvalRunRead,
    EvalSampleRead,
    EvalSetCreate,
    EvalSetRead,
    ExportCreate,
    ExportPreviewRead,
    FieldMappingRead,
    GraphBodyRead,
    GraphChunkRead,
    GraphOriginRead,
    HelperEstimateRead,
    HelperPermission,
    HelperStateRead,
    HelperUndo,
    HelperUndoRead,
    ImportCreate,
    JobStartedRead,
    JudgedQueryRead,
    JudgmentRead,
    JudgmentSet,
    LabelOptionRead,
    MapMatchesRead,
    MappingSuggestCreate,
    MapPointsRead,
    MapTextRead,
    ModelAgreementRead,
    ModelCompareRead,
    ModelItemRead,
    ModelItemsRead,
    OriginByName,
    OriginGraphRead,
    OriginPageRead,
    OriginRead,
    OriginSortName,
    OriginSummaryRead,
    OverviewRead,
    QueryBulkUpdate,
    QueryDetailRead,
    QueryPageRead,
    QueryProblem,
    QueryRead,
    QueryUpdate,
    RankedDocumentRead,
    RepeatBulkUpdate,
    RepeatListRead,
    RepeatRead,
    RepeatSampleRead,
    RepeatUpdate,
    ResultDetailRead,
    ResultDocumentRead,
    ResultGroupRead,
    ResultPageRead,
    ResultPositiveRead,
    ResultRowRead,
    SearchAnswerRead,
    SearchCreate,
    SearchHitRead,
    SearchPreviewCreate,
    SearchPreviewRead,
    SettingsRead,
    SettingsUpdate,
    SplitPieceRead,
    StatusFilter,
    SuggestionPageRead,
    SuggestionRead,
    TopicBoundaries,
    TrainedModelRead,
    TrainingCreate,
    TrainingPlanQuery,
    TrainingPlanRead,
    TrainingSettingsRead,
    TrainingStateRead,
)
from tada.system import base_models, connections, llm
from tada.system import helper as system_helper
from tada.system import model_evals as evals_service
from tada.system import training as system_training
from tada.system.config import get_settings
from tada.system.db import get_db
from tada.system.exceptions import InvalidInputError
from tada.system.models import ConnectionRole, TrainedModel
from tada.system.schemas import (
    BaseModelRead,
    DeviceFitRead,
    ExampleRead,
    ExportRead,
    HelperFixCreate,
    HelperLeftItemRead,
    HelperLeftRead,
    HelperRunRead,
    ImportRead,
    ModelEvalBoardRead,
    ModelEvalColumnCreate,
    ModelEvalCreate,
    ModelEvalDatasetOptionRead,
    ModelEvalPlanCreate,
    ModelEvalPlanRead,
    ModelEvalScoreRead,
    SplitCreate,
    SplitPreviewRead,
    SplitRead,
    SplitRequestCreate,
    SplitsRead,
    SplitUpdate,
    TrainingProgressRead,
)

router = APIRouter(prefix=f"/{retrieval_service.MODULE_NAME}", tags=["검색"])

# 목록 한 쪽의 기본 크기
DEFAULT_PAGE_SIZE = 50

# 검색어의 최대 길이
SEARCH_MAX_LENGTH = 200

# 분할 거르기 값(분할 번호 · none)의 최대 길이
SPLIT_FILTER_MAX_LENGTH = 20

Db = Annotated[AsyncSession, Depends(get_db)]
PageLimit = Annotated[int, Query(ge=1, le=records_service.MAX_PAGE_SIZE)]
PageOffset = Annotated[int, Query(ge=0)]
Search = Annotated[str | None, Query(max_length=SEARCH_MAX_LENGTH)]

# 휴지통 비우기의 대상
TrashKind = Literal["queries", "documents"]

# 학습한 버전의 평가 결과 거르기 · 묶음 · 질의로 보기의 거르기
TrainingResultFilter = Literal["all", "not_first", "miss"]
TrainingGroupBy = Literal["length", "cluster"]
TrainingItemFilter = Literal["wrong", "all_right", "split", "suspect", "mixed", "shaky"]


# ---------- 데이터셋 · 설정 ----------


@router.get("/datasets")
async def list_datasets(db: Db) -> list[DatasetSummaryRead]:
    """검색 데이터셋 목록과 개수. 최근에 바뀐 것부터."""
    summaries = await retrieval_service.list_datasets(db)
    return [_dataset_summary_read(summary) for summary in summaries]


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: int, db: Db) -> DatasetRead:
    """검색 데이터셋 하나와 설정."""
    detail = await retrieval_service.get_dataset_detail(db, dataset_id=dataset_id)
    summary = _dataset_summary_read(detail.summary)
    settings = detail.summary.settings
    return DatasetRead(
        **summary.model_dump(),
        settings=SettingsRead.model_validate(settings) if settings else None,
    )


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(dataset_id: int, db: Db) -> None:
    """데이터셋 지우기(질의 · 문서 · 판정 · 뜻 분석 · 가져오기 기록까지). 가져오거나 분석하는 중이면 409."""
    await retrieval_service.delete_dataset(db, dataset_id=dataset_id)


@router.patch("/datasets/{dataset_id}/settings")
async def update_settings(dataset_id: int, data: SettingsUpdate, db: Db) -> SettingsRead:
    """데이터셋 설정 고치기 (학습할 모델 · 길이 · 오답 수 · 오답 찾기 · 구획 제목 · 되찾기 · 쉬운 쌍 상한)."""
    settings = await repeats_service.update_settings(db, dataset_id=dataset_id, data=data)
    return SettingsRead.model_validate(settings)


# ---------- 가져오기 ----------


@router.post("/mapping/suggest")
async def suggest_mapping(data: MappingSuggestCreate) -> FieldMappingRead:
    """필드 맞춤 짐작: 원본의 열 이름으로 모양과 칸을 고른다."""
    return mapping_service.suggest_mapping(data.columns)


@router.get("/examples")
async def list_examples(db: Db) -> list[ExampleRead]:
    """내장 예시 데이터 목록 (심은 문제 · 이미 넣었으면 그 데이터셋 번호)."""
    return await examples_service.list_examples(db)


@router.post("/examples/{key}", status_code=status.HTTP_201_CREATED)
async def install_example(key: str, db: Db) -> ImportRead:
    """내장 예시를 새 데이터셋으로 가져오기 시작. 없는 예시면 404, 이미 넣었으면 409."""
    import_row = await examples_service.install_example(db, key=key)
    return ImportRead.model_validate(import_row)


@router.post("/imports", status_code=status.HTTP_201_CREATED)
async def create_import(data: ImportCreate, db: Db) -> ImportRead:
    """가져오기 시작. 새 데이터셋이면 함께 만든다. 진행률은 /api/v1/jobs/{job_id}로 본다."""
    import_row = await retrieval_service.create_import(db, data=data)
    return ImportRead.model_validate(import_row)


# ---------- 진단 ----------


@router.get("/datasets/{dataset_id}/overview")
async def get_overview(dataset_id: int, db: Db) -> OverviewRead:
    """진단: 흐름 · 단계별 검사 · 기준 검색 점수 · 분포."""
    return await overview_service.get_overview(db, dataset_id=dataset_id)


@router.get("/datasets/{dataset_id}/search/options")
async def search_options(dataset_id: int, db: Db) -> dict:
    """전송 전 모델과 선택할 수 있는 검토본을 확인한다."""
    return await preview_service.options(db, dataset_id=dataset_id)


@router.post("/datasets/{dataset_id}/search/preview")
async def preview_search(dataset_id: int, data: SearchPreviewCreate, db: Db) -> SearchPreviewRead:
    """학습 전 검색: 지금 문서를 글자나 임베딩으로 찾아 원문 번호와 함께 돌려준다."""
    return await preview_service.search(db, dataset_id=dataset_id, data=data)


# ---------- 원문 지식 정리 ----------


@router.get("/datasets/{dataset_id}/knowledge/{run_id}/questions/plan")
async def fact_questions_plan(dataset_id: int, run_id: int, db: Db) -> dict:
    return await fact_queries.plan(db, dataset_id, run_id)


@router.post("/datasets/{dataset_id}/knowledge/{run_id}/questions/generate")
async def fact_questions_generate(
    dataset_id: int, run_id: int, db: Db, data: fact_queries.Generate
) -> dict:
    return await fact_queries.generate(db, dataset_id, run_id, data)


@router.post("/datasets/{dataset_id}/knowledge/{run_id}/questions/apply")
async def fact_questions_apply(
    dataset_id: int, run_id: int, db: Db, data: fact_queries.Apply
) -> dict:
    return await fact_queries.apply(db, dataset_id, run_id, data)


@router.post("/datasets/{dataset_id}/knowledge/{run_id}/questions/evaluation")
async def fact_questions_evaluation(
    dataset_id: int, run_id: int, db: Db, data: fact_queries.Answer
) -> dict:
    return await fact_queries.apply(db, dataset_id, run_id, data)


@router.post("/datasets/{dataset_id}/knowledge/{run_id}/questions/discard")
async def fact_questions_discard(
    dataset_id: int, run_id: int, db: Db, data: fact_queries.Discard
) -> dict:
    return await fact_queries.discard(db, dataset_id, run_id, data)


@router.post("/datasets/{dataset_id}/knowledge/plan")
async def knowledge_plan(dataset_id: int, data: knowledge.Scope, db: Db) -> dict:
    """사용자가 전송 범위와 요청 상한을 확인한다. 여기서는 모델을 호출하지 않는다."""
    plan, _, _ = await knowledge.prepare(db, dataset_id, data)
    return plan


@router.post("/datasets/{dataset_id}/knowledge/preview", status_code=202)
async def knowledge_preview(dataset_id: int, data: knowledge.Start, db: Db) -> dict:
    return {"id": await knowledge.start(db, dataset_id, data)}


@router.get("/datasets/{dataset_id}/knowledge")
async def knowledge_runs(dataset_id: int, db: Db) -> list[dict]:
    return await knowledge_review.list_runs(db, dataset_id)


@router.post("/datasets/{dataset_id}/knowledge/{run_id}/cancel")
async def stop_knowledge(dataset_id: int, run_id: int, db: Db) -> dict:
    return await knowledge.stop(db, dataset_id, run_id)


@router.get("/datasets/{dataset_id}/knowledge/{run_id}")
async def knowledge_items(
    dataset_id: int,
    run_id: int,
    db: Db,
    kind: Literal["fact", "topic"] = "fact",
    state: Literal[
        "all", "draft", "approved", "rejected", "held", "stale", "blocked", "conflict"
    ] = "all",
    q: Annotated[str, Query(max_length=200)] = "",
    offset: Annotated[int, Query(ge=0)] = 0,
    number: int | None = None,
) -> dict:
    run = await knowledge_review.get_run(db, dataset_id, run_id)
    return await knowledge_review.browse(
        db, run, kind=kind, state=state, q=q.strip(), offset=offset, number=number
    )


@router.post("/datasets/{dataset_id}/knowledge/{run_id}/decisions")
async def knowledge_decision(
    dataset_id: int, run_id: int, data: knowledge_review.Decision, db: Db
) -> dict:
    run = await knowledge_review.get_run(db, dataset_id, run_id, lock=True)
    return await knowledge_review.decide(db, run, data)


# ---------- 질의 ----------


@router.get("/datasets/{dataset_id}/queries")
async def list_queries(
    dataset_id: int,
    db: Db,
    q: Search = None,
    source: QuerySource | None = None,
    status_filter: Annotated[StatusFilter, Query(alias="status")] = "active",
    problem: QueryProblem | None = None,
    split: Annotated[str | None, Query(max_length=SPLIT_FILTER_MAX_LENGTH)] = None,
    answer: AnswerShapeName | None = None,
    limit: PageLimit = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> QueryPageRead:
    """질의 한 쪽. 거르기: 검색어 · 출처 · 상태 · 문제 · 분할 · 정답 모양."""
    rows, total = await records_service.list_queries(
        db,
        dataset_id=dataset_id,
        q=q,
        source=source,
        status=status_filter,
        problem=problem,
        limit=limit,
        offset=offset,
        split=split,
        answer=answer,
    )
    return QueryPageRead(
        items=[_query_read(row) for row in rows], total=total, limit=limit, offset=offset
    )


@router.get("/datasets/{dataset_id}/origins/summary")
async def get_origin_summary(dataset_id: int, db: Db) -> OriginSummaryRead:
    """코퍼스 탭 머리: 원문 · 문서 · 같은 글 · 원문 속성 · 정답 모양."""
    summary = await origins_service.origin_summary(db, dataset_id=dataset_id)
    return OriginSummaryRead(
        origins=summary.origins,
        by_group=summary.by_group,
        by_split=summary.by_split,
        by_single=summary.by_single,
        documents=summary.documents,
        max_parts=summary.max_parts,
        same_groups=summary.same_groups,
        same_documents=summary.same_documents,
        attribute_columns=summary.attribute_columns,
        with_attributes=summary.with_attributes,
        answer_shapes=summary.answer_shapes,
    )


@router.get("/datasets/{dataset_id}/origins")
async def list_origins(
    dataset_id: int,
    db: Db,
    q: Search = None,
    by: OriginByName | None = None,
    sort: OriginSortName = "parts",
    limit: PageLimit = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> OriginPageRead:
    """원문 한 쪽. 거르기: 검색어(제목 · 원문 칸 · 원문 속성) · 정한 방법. 정렬: 조각 · 정답 질의 · 번호."""
    rows, total = await origins_service.list_origins(
        db, dataset_id=dataset_id, q=q, by=by, sort=sort, limit=limit, offset=offset
    )
    return OriginPageRead(
        items=[
            OriginRead(
                id=row.id,
                title=row.title,
                snippet=row.snippet,
                origin_by=row.origin_by,  # type: ignore[arg-type]
                group_key=row.group_key,
                parts=row.parts,
                same_body=row.same_body,
                queries=row.queries,
                attributes=row.attributes,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/datasets/{dataset_id}/origins/queries")
async def list_answer_queries(
    dataset_id: int,
    db: Db,
    q: Search = None,
    shape: AnswerShapeName | None = None,
    limit: PageLimit = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> AnswerQueryPageRead:
    """정답이 있는 학습에 쓰는 질의 한 쪽과 정답 모양별 수. 흩어진 것부터."""
    rows, total, counts = await origins_service.list_answer_queries(
        db, dataset_id=dataset_id, shape=shape, q=q, limit=limit, offset=offset
    )
    return AnswerQueryPageRead(
        items=[_answer_query_read(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
        counts=counts,
    )


@router.get("/datasets/{dataset_id}/origins/{number}/graph")
async def get_origin_graph(dataset_id: int, number: int, db: Db) -> OriginGraphRead:
    """고른 원문의 그림: 조각 · 같은 글로 이어진 다른 원문 · 정답 질의."""
    graph = await origins_service.origin_graph(db, dataset_id=dataset_id, number=number)
    return _origin_graph_read(graph)


@router.get("/queries/{query_id}/graph")
async def get_query_graph(query_id: int, db: Db) -> OriginGraphRead:
    """고른 질의의 그림: 정답 조각과 그 같은 글이 든 원문들."""
    query = await records_service.get_query(db, query_id=query_id)
    graph = await origins_service.query_graph(db, query=query)
    return _origin_graph_read(graph)


@router.get("/queries/{query_id}")
async def get_query(query_id: int, db: Db) -> QueryDetailRead:
    """질의 패널: 질의와 판정 · 기준 검색 순위(상위 10 + 10위 밖 판정)."""
    detail = await records_service.get_query_detail(db, query_id=query_id)
    return QueryDetailRead(
        query=_query_read(detail.row),
        first_positive_rank=detail.first_positive_rank,
        ranked=[_ranked_read(item) for item in detail.ranked],
        outside=[_ranked_read(item) for item in detail.outside],
        has_ranking=detail.has_ranking,
    )


@router.patch("/queries/{query_id}")
async def update_query(query_id: int, data: QueryUpdate, db: Db) -> QueryDetailRead:
    """질의 고치기 (글 · 분할 · 학습 제외 · 휴지통). 그 사이 고쳤으면 409."""
    await records_service.update_query(db, query_id=query_id, data=data)
    return await get_query(query_id, db)


@router.post("/datasets/{dataset_id}/queries/bulk")
async def bulk_update_queries(dataset_id: int, data: QueryBulkUpdate, db: Db) -> ChangedRead:
    """여러 질의에 한 번에 (학습 제외 · 포함 · 휴지통 · 되살리기 · 분할)."""
    changed = await records_service.bulk_update_queries(db, dataset_id=dataset_id, data=data)
    return ChangedRead(changed=changed)


# ---------- 분할 (분할 탭) ----------


@router.get("/datasets/{dataset_id}/splits")
async def get_splits(dataset_id: int, db: Db) -> SplitsRead:
    """분할 탭: 분할 카드 · 출처 × 분할 · 누수 · 기록 · 나누기에서 고를 것. 없으면 404."""
    return await splitting_service.summary(db, dataset_id=dataset_id)


@router.post("/datasets/{dataset_id}/splits", status_code=status.HTTP_201_CREATED)
async def create_split(dataset_id: int, data: SplitCreate, db: Db) -> SplitRead:
    """빈 분할 만들기. 없으면 404, 이름이 겹치면 409."""
    return await splitting_service.create_split(db, dataset_id=dataset_id, data=data)


@router.patch("/datasets/{dataset_id}/splits/{split_id}")
async def update_split(dataset_id: int, split_id: int, data: SplitUpdate, db: Db) -> SplitsRead:
    """분할 이름 바꾸기. 없으면 404, 이름이 겹치면 409."""
    await splitting_service.update_split(db, dataset_id=dataset_id, split_id=split_id, data=data)
    return await splitting_service.summary(db, dataset_id=dataset_id)


@router.delete("/datasets/{dataset_id}/splits/{split_id}")
async def delete_split(
    dataset_id: int, split_id: int, db: Db, merge_into: int | None = None
) -> SplitsRead:
    """분할 지우기: merge_into를 주면 그 분할에 합치고, 아니면 질의를 분할 없음으로. 없으면 404, 같은 분할이면 422."""
    await splitting_service.delete_split(
        db, dataset_id=dataset_id, split_id=split_id, merge_into=merge_into
    )
    return await splitting_service.summary(db, dataset_id=dataset_id)


@router.post("/datasets/{dataset_id}/splits/preview")
async def preview_split(dataset_id: int, data: SplitRequestCreate, db: Db) -> SplitPreviewRead:
    """나누기 미리 보기(바꾸지 않음). 없으면 404, 입력이 틀리면 422 · 409."""
    return await splitting_service.preview(db, dataset_id=dataset_id, request=data)


@router.post("/datasets/{dataset_id}/splits/apply")
async def apply_split(dataset_id: int, data: SplitRequestCreate, db: Db) -> SplitsRead:
    """나누기 적용(새 분할 · 옮기기 · 기록). 없으면 404, 입력이 틀리면 422 · 409."""
    await splitting_service.apply(db, dataset_id=dataset_id, request=data)
    return await splitting_service.summary(db, dataset_id=dataset_id)


@router.get("/datasets/{dataset_id}/splits/fix-leaks/preview")
async def preview_fix_split_leaks(
    dataset_id: int, db: Db, protect_eval: bool = True
) -> SplitPreviewRead:
    return await splitting_service.preview_fix(db, dataset_id=dataset_id, protect_eval=protect_eval)


@router.post("/datasets/{dataset_id}/splits/fix-leaks")
async def fix_split_leaks(dataset_id: int, db: Db, protect_eval: bool = False) -> SplitsRead:
    """누수 묶음(분할 둘 이상에 걸침)을 한 분할로 맞춘다. 없으면 404."""
    await splitting_service.fix_leaks(db, dataset_id=dataset_id, protect_eval=protect_eval)
    return await splitting_service.summary(db, dataset_id=dataset_id)


@router.post("/datasets/{dataset_id}/splits/logs/{log_id}/undo")
async def undo_split(dataset_id: int, log_id: int, db: Db) -> SplitsRead:
    """가장 최근의 나누기 · 옮기기 되돌리기. 없으면 404, 가장 최근 일이 아니면 409."""
    await splitting_service.undo(db, dataset_id=dataset_id, log_id=log_id)
    return await splitting_service.summary(db, dataset_id=dataset_id)


@router.get("/datasets/{dataset_id}/documents")
async def list_documents(
    dataset_id: int,
    db: Db,
    q: Search = None,
    use: DocumentUse | None = None,
    status_filter: Annotated[StatusFilter, Query(alias="status")] = "active",
    problem: DocumentProblem | None = None,
    limit: PageLimit = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> DocumentPageRead:
    """문서 한 쪽. 거르기: 검색어 · 쓰임 · 상태 · 문제."""
    rows, total = await records_service.list_documents(
        db,
        dataset_id=dataset_id,
        q=q,
        use=use,
        status=status_filter,
        problem=problem,
        limit=limit,
        offset=offset,
    )
    return DocumentPageRead(
        items=[_document_read(row) for row in rows], total=total, limit=limit, offset=offset
    )


@router.get("/documents/{document_id}")
async def get_document(document_id: int, db: Db) -> DocumentDetailRead:
    """문서 패널: 문서와 쓰는 질의 · 가까운 질의 · 만든 질의 · 같은 원문의 조각 · 세 층."""
    detail = await records_service.get_document_detail(db, document_id=document_id)
    layers = detail.layers
    return DocumentDetailRead(
        semantic_requests=topic_split.request_count(detail.row.document.text),
        document=_document_read(detail.row),
        uses=[_judged_query_read(item) for item in detail.uses],
        nearby=[_judged_query_read(item) for item in detail.nearby],
        synthetic=[_judged_query_read(item) for item in detail.synthetic],
        siblings=[records_service.brief(document) for document in detail.siblings],
        layers=DocumentLayersRead(
            origin=layers.origin,
            order=layers.order,
            parts=layers.parts,
            origin_by=layers.origin_by,  # type: ignore[arg-type]
            same_body=[records_service.brief(document) for document in layers.same_body],
        )
        if layers
        else None,
    )


@router.get("/documents/{document_id}/original")
async def get_document_original(document_id: int, db: Db) -> DocumentOriginalRead:
    """조각과 나누기 전 원문을 함께 읽는다. 앞뒤 이동에는 코퍼스 문서만 쓴다."""
    document = await records_service.get_document(db, document_id=document_id)
    page = await origins_service.original_page(db, document=document)
    root = page.root
    positions = await origins_service.import_positions(db, root.dataset_id, {root.id})
    return DocumentOriginalRead(
        root_id=root.id,
        positions=origins_service.describe_positions(positions[root.id], root.text),
        title=root.title,
        doc_key=root.doc_key,
        group_key=root.group_key,
        attributes=root.attributes,
        header=root.header,
        text=root.text,
        document_id=document.id,
        row_version=document.row_version,
        section=document.section,
        passage=document.text if document.id != root.id else None,
        is_trashed=document.trashed_at is not None,
        order=page.order,
        parts=page.parts,
        previous_id=page.previous_id,
        next_id=page.next_id,
    )


@router.patch("/documents/{document_id}")
async def update_document(document_id: int, data: DocumentUpdate, db: Db) -> DocumentDetailRead:
    """문서 고치기 (제목 · 본문 · 질의 안 만듦 · 휴지통). 그 사이 고쳤으면 409."""
    await records_service.update_document(db, document_id=document_id, data=data)
    return await get_document(document_id, db)


@router.post("/datasets/{dataset_id}/documents/bulk")
async def bulk_update_documents(dataset_id: int, data: DocumentBulkUpdate, db: Db) -> ChangedRead:
    """여러 문서에 한 번에 (휴지통 · 되살리기 · 질의 안 만듦 · 분할)."""
    changed = await records_service.bulk_update_documents(db, dataset_id=dataset_id, data=data)
    return ChangedRead(changed=changed)


# ---------- 반복 구간 ----------


@router.get("/datasets/{dataset_id}/repeats")
async def list_repeats(dataset_id: int, db: Db) -> RepeatListRead:
    """반복 구간 목록(메타 모양 먼저, 많이 든 것부터)과 결정별 수."""
    found = await repeats_service.list_repeats(db, dataset_id=dataset_id)
    return RepeatListRead(
        items=[RepeatRead.model_validate(item) for item in found.items],
        counts=found.counts,
        documents=found.documents,
        scanned_at=found.scanned_at,
    )


@router.patch("/repeats/{repeat_id}")
async def decide_repeat(repeat_id: int, data: RepeatUpdate, db: Db) -> RepeatRead:
    """반복 구간 고르기 (떼기 · 남김 · 고르기 전). 든 문서의 학습 글을 다시 만든다."""
    repeat = await repeats_service.decide_repeat(db, repeat_id=repeat_id, decision=data.decision)
    return RepeatRead.model_validate(repeat)


@router.post("/datasets/{dataset_id}/repeats/bulk")
async def decide_repeats(dataset_id: int, data: RepeatBulkUpdate, db: Db) -> ChangedRead:
    """반복 구간 여럿을 한 번에 고르기 (떼기 · 남김 · 고르기 전 · 제안대로). changed는 결정이 바뀐 수."""
    changed = await repeats_service.decide_repeats(
        db,
        dataset_id=dataset_id,
        repeat_ids=data.repeat_ids,
        decision=data.decision,
        follow_suggestion=data.follow_suggestion,
    )
    return ChangedRead(changed=changed)


@router.get("/repeats/{repeat_id}/samples")
async def get_repeat_samples(repeat_id: int, db: Db) -> list[RepeatSampleRead]:
    """반복 구간이 든 보기 문서 몇 개와 그 안의 구간(앞뒤 글과 함께)."""
    samples = await repeats_service.repeat_samples(db, repeat_id=repeat_id)
    return [
        RepeatSampleRead(
            document_id=sample.document_id,
            title=sample.title,
            before=sample.before,
            span=sample.span,
            after=sample.after,
        )
        for sample in samples
    ]


@router.post("/datasets/{dataset_id}/repeats/scan", status_code=status.HTTP_201_CREATED)
async def scan_repeats(dataset_id: int, db: Db) -> JobStartedRead:
    """반복 구간 살피기: 다시 찾고 모든 문서의 학습 글 · 표시를 다시 만드는 작업을 넣는다."""
    job_id = await repeats_service.start_scan(db, dataset_id=dataset_id)
    return JobStartedRead(job_id=job_id)


# ---------- 판정 ----------


@router.put("/queries/{query_id}/judgments/{document_id}")
async def set_judgment(query_id: int, document_id: int, data: JudgmentSet, db: Db) -> JudgmentRead:
    """판정 두기 (등급 0 = 오답 · 1~3 = 정답). 이 쌍의 대기 중인 제안은 닫는다."""
    judgment = await records_service.set_judgment(
        db,
        query_id=query_id,
        document_id=document_id,
        grade=data.grade,
        restore_conflict=data.restore_conflict,
    )
    return JudgmentRead.model_validate(judgment)


@router.delete(
    "/queries/{query_id}/judgments/{document_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def delete_judgment(query_id: int, document_id: int, db: Db) -> None:
    """판정 떼기 (모름으로). 판정이 없으면 404."""
    await records_service.delete_judgment(db, query_id=query_id, document_id=document_id)


@router.delete("/datasets/{dataset_id}/trash")
async def empty_trash(
    dataset_id: int, db: Db, kind: Annotated[TrashKind, Query()] = "queries"
) -> ChangedRead:
    """휴지통 비우기: 휴지통의 질의(또는 문서)를 영구히 지운다. 되돌릴 수 없다."""
    changed = await records_service.empty_trash(db, dataset_id=dataset_id, kind=kind)
    return ChangedRead(changed=changed)


@router.get("/documents/{document_id}/split/preview")
async def preview_document_split(document_id: int, db: Db) -> DocumentSplitPreviewRead:
    """저장하기 전, 나눠질 문서 조각과 정답 배치를 확인한다."""
    plan = await edits.prepare_split(db, document_id=document_id)
    return _split_preview(plan)


@router.post("/documents/{document_id}/split/semantic-preview")
async def preview_semantic_split(document_id: int, db: Db) -> DocumentSplitPreviewRead:
    """기본 LLM에 경계 번호만 요청한다. 적용 단계에서는 다시 요청하지 않는다."""
    connection = await connections.get_connection(db, role=ConnectionRole.LLM)
    if not connection or not connection.model:
        raise InvalidInputError(helper_service.LLM_NOT_CONNECTED_MESSAGE)

    async def ask(messages: list[llm.ChatMessage]) -> str:
        return await llm.complete(
            connection, messages=messages, max_tokens=topic_split.REPLY_TOKENS
        )

    return _split_preview(await edits.prepare_split(db, document_id=document_id, ask=ask))


def _split_preview(plan: edits.DocumentSplit) -> DocumentSplitPreviewRead:
    positives = Counter(index for row, index in plan.assignments if row.grade >= 1)
    return DocumentSplitPreviewRead(
        starts=plan.starts,
        preview_key=plan.fingerprint,
        limit=plan.limit,
        overlap=plan.overlap,
        tokenizer=plan.tokenizer,
        pieces=[
            SplitPieceRead(
                section=chunk.section,
                snippet=chunk.text
                if plan.starts is not None
                else chunk.text[: records_service.SNIPPET_LENGTH],
                tokens=chunk.tokens,
                positives=positives[i],
            )
            for i, chunk in enumerate(plan.chunks)
        ],
    )


@router.post("/documents/{document_id}/split")
async def split_document(
    document_id: int, db: Db, preview_key: str | None = None, data: TopicBoundaries | None = None
) -> ChangedRead:
    """문서 나누기: 원문을 가리고 청크를 더한다. changed는 만든 청크 수. 길지 않으면 422."""
    pieces = await records_service.split_document(
        db, document_id=document_id, preview_key=preview_key, starts=data.starts if data else None
    )
    return ChangedRead(changed=pieces)


@router.post("/documents/{document_id}/unsplit")
async def unsplit_document(document_id: int, db: Db) -> ChangedRead:
    """나누기 되돌리기: 청크를 지우고 원문을 되살린다. changed는 지운 청크 수."""
    removed = await records_service.unsplit_document(db, document_id=document_id)
    return ChangedRead(changed=removed)


# ---------- 뜻 분석 · 지도 ----------


@router.get("/datasets/{dataset_id}/map")
async def get_analysis(dataset_id: int, db: Db) -> AnalysisStateRead:
    """뜻 분석 상태: 다 만든 것 · 도는(또는 막 끝난) 것 · 분석 이후 바뀌었는지 · 모델."""
    state = await semantic_service.get_analysis_state(db, dataset_id=dataset_id)
    return _analysis_state_read(state)


@router.post("/datasets/{dataset_id}/map")
async def start_analysis(dataset_id: int, db: Db) -> AnalysisStateRead:
    """뜻 분석 시작. 이미 도는 중이면 409, 임베딩 미연결 · 문서 없음이면 422."""
    state = await semantic_service.start_analysis(db, dataset_id=dataset_id)
    return _analysis_state_read(state)


@router.post("/datasets/{dataset_id}/map/cancel")
async def cancel_analysis(dataset_id: int, db: Db) -> AnalysisStateRead:
    """도는 뜻 분석 멈추기. 도는 것이 없으면 409."""
    state = await semantic_service.cancel_analysis(db, dataset_id=dataset_id)
    return _analysis_state_read(state)


@router.get("/datasets/{dataset_id}/map/points")
async def get_map_points(dataset_id: int, db: Db) -> MapPointsRead:
    """지도의 점들 (칸마다 목록). 뜻 분석이 없으면 404."""
    return await semantic_service.list_map_points(db, dataset_id=dataset_id)


@router.get("/datasets/{dataset_id}/map/matches")
async def get_map_matches(
    dataset_id: int, db: Db, q: Annotated[str, Query(min_length=1, max_length=SEARCH_MAX_LENGTH)]
) -> MapMatchesRead:
    """검색어가 든 질의 · 문서 번호들 (지도 강조)."""
    query_ids, document_ids = await semantic_service.map_matches(db, dataset_id=dataset_id, q=q)
    return MapMatchesRead(query_ids=query_ids, document_ids=document_ids)


@router.get("/datasets/{dataset_id}/map/text")
async def get_map_text(dataset_id: int, kind: ItemKind, item_id: int, db: Db) -> MapTextRead:
    """지도 점 하나의 글 (말풍선)."""
    text, title = await semantic_service.map_text(
        db, dataset_id=dataset_id, kind=kind, item_id=item_id
    )
    return MapTextRead(text=text, title=title)


# ---------- 제안 ----------


@router.get("/datasets/{dataset_id}/suggestions")
async def list_suggestions(
    dataset_id: int,
    db: Db,
    kind: SuggestionKind | None = None,
    decided: bool = False,
    limit: PageLimit = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> SuggestionPageRead:
    """제안 한 쪽과 종류별 대기 수. 뜻 분석이 없으면 404."""
    page = await suggestions_service.list_suggestions(
        db, dataset_id=dataset_id, kind=kind, decided=decided, limit=limit, offset=offset
    )
    return SuggestionPageRead(
        items=[
            SuggestionRead(
                id=row.suggestion.id,
                kind=SuggestionKind(row.suggestion.kind),
                query_id=row.suggestion.query_id,
                query_text=row.query_text,
                document=records_service.brief(row.document),
                grade=row.grade,
                rank=row.suggestion.rank,
                similarity=row.suggestion.similarity,
                decision_model_probability=row.suggestion.decision_model_probability,
                is_confirmed=row.suggestion.is_confirmed,
                decision=row.suggestion.decision,  # type: ignore[arg-type]
            )
            for row in page.rows
        ],
        total=page.total,
        limit=limit,
        offset=offset,
        pending_counts=page.pending_counts,
        confirmed_pending=page.confirmed_pending,
    )


@router.post("/suggestions/{suggestion_id}/accept")
async def accept_suggestion(suggestion_id: int, db: Db) -> ChangedRead:
    """제안 수락 (판정을 바꾼다). 이미 판단했으면 409."""
    changed = await suggestions_service.accept_suggestion(db, suggestion_id=suggestion_id)
    return ChangedRead(changed=changed)


@router.post("/suggestions/{suggestion_id}/keep")
async def keep_suggestion(suggestion_id: int, db: Db) -> ChangedRead:
    """제안 유지 (판정 그대로, 다음 분석에서도 묻지 않음). 이미 판단했으면 409."""
    changed = await suggestions_service.keep_suggestion(db, suggestion_id=suggestion_id)
    return ChangedRead(changed=changed)


@router.post("/datasets/{dataset_id}/suggestions/accept-confirmed")
async def accept_confirmed_suggestions(dataset_id: int, db: Db) -> ChangedRead:
    """판정 모델이 확인한 대기 제안을 모두 수락한다."""
    changed = await suggestions_service.accept_confirmed(db, dataset_id=dataset_id)
    return ChangedRead(changed=changed)


# ---------- 에이전트 ----------


@router.get("/datasets/{dataset_id}/helper")
async def get_helper(dataset_id: int, db: Db) -> HelperStateRead:
    """데이터셋의 가장 최근 에이전트 실행과 되돌린 카드 번호들."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    run = await system_helper.latest_run(
        db, module=retrieval_service.MODULE_NAME, dataset_id=dataset_id
    )
    undone = await helper_changes.undone_event_ids(db, run_id=run.id) if run else []
    return HelperStateRead(
        run=HelperRunRead.model_validate(run) if run else None, undone_events=undone
    )


@router.post("/datasets/{dataset_id}/helper", status_code=status.HTTP_201_CREATED)
async def start_helper(dataset_id: int, db: Db, rules_only: bool = False) -> HelperRunRead:
    """기본 에이전트 또는 모델을 사용하지 않는 규칙 정리를 시작한다."""
    run = await helper_service.start_helper(db, dataset_id=dataset_id, rules_only=rules_only)
    return HelperRunRead.model_validate(run)


@router.post("/helper/{run_id}/undo")
async def undo_helper(run_id: int, data: HelperUndo, db: Db) -> HelperUndoRead:
    """에이전트가 바꾼 것을 되돌린다(카드 하나 또는 실행 전체). 도는 중이면 409."""
    result = await helper_service.undo_helper(db, run_id=run_id, event_id=data.event_id)
    return HelperUndoRead(reverted=result.reverted, skipped=result.skipped)


@router.post("/helper/{run_id}/permission")
async def answer_helper_permission(run_id: int, data: HelperPermission, db: Db) -> HelperRunRead:
    """허락에 답한다 (문서 나누기 · 질의 만들기). 기다리는 중이 아니면 409."""
    run = await helper_service.answer_permission(
        db, run_id=run_id, approve=data.approve, action=data.action
    )
    return HelperRunRead.model_validate(run)


@router.get("/datasets/{dataset_id}/helper/estimate")
async def estimate_helper(
    dataset_id: int,
    db: Db,
    chunk_tokens: Annotated[int, Query(ge=MAX_TOKENS_RANGE[0], le=MAX_TOKENS_RANGE[1])],
    overlap: Annotated[int, Query(ge=CHUNK_OVERLAP_RANGE[0], le=CHUNK_OVERLAP_RANGE[1])] = 0,
    per_chunk: Annotated[
        int, Query(ge=QUERIES_PER_CHUNK_RANGE[0], le=QUERIES_PER_CHUNK_RANGE[1])
    ] = 2,
) -> HelperEstimateRead:
    """에이전트 실행 설정 카드의 어림: 고른 값으로 나누면 청크 몇 · 질의 몇 · LLM 토큰 얼마. 없으면 404."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    found = await generation_service.estimate(
        db, dataset_id=dataset_id, chunk_tokens=chunk_tokens, overlap=overlap, per_chunk=per_chunk
    )
    return HelperEstimateRead(**vars(found))


@router.get("/datasets/{dataset_id}/helper/left")
async def list_helper_left(dataset_id: int, db: Db) -> HelperLeftRead:
    """에이전트가 끝난 뒤 남은 것 (지금 진단으로 센다). 실행이 없으면 빈 목록. 데이터셋이 없으면 404."""
    items = await helper_service.left_items(db, dataset_id=dataset_id)
    return HelperLeftRead(items=[HelperLeftItemRead(**vars(item)) for item in items])


@router.post("/datasets/{dataset_id}/helper/fix", status_code=status.HTTP_201_CREATED)
async def fix_helper(dataset_id: int, data: HelperFixCreate, db: Db) -> HelperRunRead:
    """AI로 고치기 (고른 남은 것). LLM이 없거나 고칠 수 없는 것을 고르면 422, 도는 중이면 409."""
    run = await helper_service.start_fix(db, dataset_id=dataset_id, keys=data.keys)
    return HelperRunRead.model_validate(run)


# ---------- 내보내기 · 다시 찾기 ----------


@router.post("/datasets/{dataset_id}/exports/preview")
async def preview_export(dataset_id: int, data: ExportCreate, db: Db) -> ExportPreviewRead:
    """내보내기 미리 보기: 한 줄 · 파일마다 수 · 출처별 판정 수 · 남은 주의."""
    return await exporting_service.preview(db, dataset_id=dataset_id, data=data)


@router.post("/datasets/{dataset_id}/exports", status_code=status.HTTP_201_CREATED)
async def create_export(dataset_id: int, data: ExportCreate, db: Db) -> list[ExportRead]:
    """내보내기 시작 (고른 모양마다 하나). 심각이 남았으면 409. 파일은 /api/v1/exports/{id}/file."""
    exports = await exporting_service.create_exports(db, dataset_id=dataset_id, data=data)
    return [ExportRead.model_validate(export) for export in exports]


@router.post("/datasets/{dataset_id}/remine", status_code=status.HTTP_201_CREATED)
async def remine(dataset_id: int, db: Db) -> JobStartedRead:
    """오답 다시 찾기: 찾은 오답을 떼고 지금 설정으로 다시 찾는 작업을 넣는다."""
    job_id = await mining_service.start_mining(db, dataset_id=dataset_id, remine=True)
    return JobStartedRead(job_id=job_id)


@router.post("/datasets/{dataset_id}/mine", status_code=status.HTTP_201_CREATED)
async def mine(dataset_id: int, db: Db) -> JobStartedRead:
    """오답 찾기: 오답 풀이 모자란 질의만 채우는 작업을 넣는다."""
    job_id = await mining_service.start_mining(db, dataset_id=dataset_id, remine=False)
    return JobStartedRead(job_id=job_id)


@router.post("/datasets/{dataset_id}/negative-scan", status_code=status.HTTP_201_CREATED)
async def scan_negatives(dataset_id: int, db: Db) -> JobStartedRead:
    """오답 훑기: 순위 묶음 × 문턱의 거짓 오답 비율을 재는 작업을 넣는다. 결과는 설정의 negative_scan."""
    job_id = await mining_service.start_negative_scan(db, dataset_id=dataset_id)
    return JobStartedRead(job_id=job_id)


# ---------- 응답 모양 ----------


def _analysis_state_read(state: semantic_service.AnalysisState) -> AnalysisStateRead:
    return AnalysisStateRead(
        done=AnalysisRead.model_validate(state.done) if state.done else None,
        run=AnalysisRead.model_validate(state.run) if state.run else None,
        outdated=state.outdated,
        model=state.model,
    )


def _dataset_summary_read(summary: retrieval_service.DatasetSummary) -> DatasetSummaryRead:
    dataset = summary.dataset
    settings = summary.settings
    return DatasetSummaryRead(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        query_count=summary.query_count,
        document_count=summary.document_count,
        split_count=summary.split_count,
        judgment_count=summary.judgment_count,
        positive_count=summary.positive_count,
        negative_count=summary.negative_count,
        trash_count=summary.trash_count,
        importing=summary.importing,
        shape=settings.shape if settings else None,  # type: ignore[arg-type]
        entry_stage=retrieval_service.entry_stage(settings),
        created_at=dataset.created_at,
        updated_at=dataset.updated_at,
    )


def _query_read(row: records_service.QueryRow) -> QueryRead:
    query = row.query
    return QueryRead(
        id=query.id,
        dataset_id=query.dataset_id,
        text=query.text,
        source=QuerySource(query.source),
        source_document_id=query.source_document_id,
        answer=query.answer,
        exclude_reason=query.exclude_reason,  # type: ignore[arg-type]
        split_id=query.split_id,
        split_name=row.split_name,
        is_trashed=query.trashed_at is not None,
        trashed_at=query.trashed_at,
        row_version=query.row_version,
        extra=query.extra,
        import_id=query.import_id,
        created_at=query.created_at,
        updated_at=query.updated_at,
        positive_count=row.positive_count,
        negative_count=row.negative_count,
        positives=row.positives,
        marks=row.marks,
    )


def _document_read(row: records_service.DocumentRow) -> DocumentRead:
    document = row.document
    return DocumentRead(
        id=document.id,
        dataset_id=document.dataset_id,
        doc_key=document.doc_key,
        title=document.title,
        text=document.text,
        header=document.header,
        section=document.section,
        group_key=document.group_key,
        attributes=document.attributes,
        training_text=document.training_text,
        token_count=document.token_count,
        source_document_id=document.source_document_id,
        chunk_index=document.chunk_index,
        skip_generation=document.skip_generation,
        is_trashed=document.trashed_at is not None,
        is_replaced=document.replaced_at is not None,
        row_version=document.row_version,
        extra=document.extra,
        import_id=document.import_id,
        created_at=document.created_at,
        updated_at=document.updated_at,
        positive_count=row.positive_count,
        negative_count=row.negative_count,
        synthetic_count=row.synthetic_count,
        marks=row.marks,
    )


def _ranked_read(item: records_service.RankedItem) -> RankedDocumentRead:
    return RankedDocumentRead(
        document=records_service.brief(item.document),
        grade=item.grade,
        conflict=item.conflict,
        source=item.source,  # type: ignore[arg-type]
        rank=item.rank,
        similarity=item.similarity,
        flag=item.flag,  # type: ignore[arg-type]
        decision_model_probability=item.decision_model_probability,
    )


def _judged_query_read(item: records_service.JudgedQuery) -> JudgedQueryRead:
    return JudgedQueryRead(
        query_id=item.query.id,
        text=item.query.text,
        grade=item.grade,
        rank=item.rank,
        similarity=item.similarity,
        decision_model_probability=item.decision_model_probability,
    )


# ---------- 학습 (검색 임베딩) ----------


@router.get("/datasets/{dataset_id}/training")
async def get_training(dataset_id: int, db: Db) -> TrainingStateRead:
    """학습 · 모델 모드의 상태: 계획 · 버전 · 도는 학습 · 베이스 점수 · 데이터가 바뀌었는지. 없으면 404."""
    plan = await training_service.training_plan(db, dataset_id=dataset_id)
    models = await system_training.list_models(db, dataset_id=dataset_id)
    run = await training_service.latest_training_run(db, dataset_id=dataset_id)
    progress = await training_service.job_progress(db, run=run)
    bases = await training_service.base_scores(db, dataset_id=dataset_id)
    best = system_training.best_of(models)
    return TrainingStateRead(
        plan=_training_plan_read(plan),
        models=[_trained_model_read(model) for model in models],
        best=best.number if best is not None else None,
        run=HelperRunRead.model_validate(run) if run is not None else None,
        progress=TrainingProgressRead(**progress) if progress is not None else None,
        bases=[
            BaseScoreRead.model_validate(item).model_copy(
                update={"metrics": {k: v for k, v in item.metrics.items() if k != "per_query"}}
            )
            for item in bases
        ],
        data_changed=best is not None and best.data_key != plan.data_key,
    )


@router.get("/datasets/{dataset_id}/training/plan")
async def get_training_plan(
    dataset_id: int, db: Db, query: Annotated[TrainingPlanQuery, Query()]
) -> TrainingPlanRead:
    """직접 정한 설정 · 고른 베이스 모델 · 분할 자리로 다시 잰 계획. 데이터셋 · 베이스 모델 · 고른 분할이 없으면 404,
    범위를 넘거나 분할 자리가 틀리면 422."""
    plan = await training_service.training_plan(
        db,
        dataset_id=dataset_id,
        manual=query.model_dump(exclude_none=True, exclude={"base", "splits", "device"}),
        device=query.device,
        base=query.base,
        chosen_splits=query.splits,
    )
    return _training_plan_read(plan)


@router.post("/datasets/{dataset_id}/training", status_code=status.HTTP_201_CREATED)
async def start_training(dataset_id: int, data: TrainingCreate, db: Db) -> HelperRunRead:
    """학습 시작(한 번 학습). 베이스 모델 · 질의 · 평가셋이 모자라거나 장치가 맞지 않거나 범위를 넘거나
    분할 자리가 틀리면 422, 고른 분할이 없으면 404, 에이전트가 도는 중이면 409."""
    run = await training_service.start_training(
        db,
        dataset_id=dataset_id,
        device=data.device,
        manual=data.settings.model_dump(exclude_none=True) if data.settings else None,
        base=data.base,
        keep_files=data.keep_files,
        chosen_splits=data.splits,
        method=data.method,
    )
    return HelperRunRead.model_validate(run)


@router.get("/datasets/{dataset_id}/training/helper")
async def get_training_helper(dataset_id: int, db: Db) -> HelperStateRead:
    """학습 에이전트의 가장 최근 실행 (학습 모드의 에이전트 창). 데이터셋이 없으면 404."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    run = await training_service.latest_training_run(db, dataset_id=dataset_id)
    if run is None:
        return HelperStateRead(run=None, undone_events=[])
    return HelperStateRead(run=HelperRunRead.model_validate(run), undone_events=[])


@router.get("/datasets/{dataset_id}/training/models/{number}")
async def get_trained_model(dataset_id: int, number: int, db: Db) -> TrainedModelRead:
    """검색 버전 하나. 데이터셋 · 버전이 없으면 404."""
    model = await training_service.get_version(db, dataset_id=dataset_id, number=number)
    return _trained_model_read(model)


@router.get("/datasets/{dataset_id}/training/models/{number}/results")
async def list_model_results(
    dataset_id: int,
    number: int,
    db: Db,
    result: TrainingResultFilter = "all",
    limit: Annotated[int, Query(ge=1, le=training_service.MAX_RESULT_PAGE)] = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> ResultPageRead:
    """버전의 평가 결과(나쁜 순): 모두 · 1위 아님 · 위 10 밖. 버전이 없으면 404."""
    page = await training_service.model_results(
        db, dataset_id=dataset_id, number=number, result=result, limit=limit, offset=offset
    )
    return ResultPageRead(
        rows=[ResultRowRead(**vars(row)) for row in page.rows],
        total=page.total,
        counts=page.counts,
    )


@router.get("/datasets/{dataset_id}/training/models/{number}/results/{query_id}")
async def get_model_result(dataset_id: int, number: int, query_id: int, db: Db) -> ResultDetailRead:
    """버전의 평가 질의 하나 자세히(위 10 · 정답들의 순위). 버전이나 그 질의의 결과가 없으면 404."""
    detail = await training_service.result_detail(
        db, dataset_id=dataset_id, number=number, query_id=query_id
    )
    return ResultDetailRead(
        query_id=detail.query_id,
        text=detail.text,
        rank=detail.rank,
        base_rank=detail.base_rank,
        ndcg=detail.ndcg,
        top=[ResultDocumentRead(**vars(item)) for item in detail.top],
        positives=[
            ResultPositiveRead(document_id=doc, grade=grade, rank=rank, text=text)
            for doc, grade, rank, text in detail.positives
        ],
    )


@router.get("/datasets/{dataset_id}/training/models/{number}/groups")
async def list_model_groups(
    dataset_id: int, number: int, db: Db, by: TrainingGroupBy = "length"
) -> list[ResultGroupRead]:
    """버전의 평가 결과를 묶음마다(질의 길이 · 정답 문서의 뜻 분석 무리). 버전이 없으면 404."""
    rows = await training_service.result_groups(db, dataset_id=dataset_id, number=number, by=by)
    return [ResultGroupRead(**vars(row)) for row in rows]


@router.post("/datasets/{dataset_id}/training/models/{number}/search")
async def search_with_model(
    dataset_id: int, number: int, data: SearchCreate, db: Db
) -> SearchAnswerRead:
    """써 보기: 로드한 버전으로 질의 하나를 찾는다. 버전이 없으면 404, 검색 버전이 아니면 422,
    로드되어 있지 않거나 준비 전이면 409, 모델 서버가 답하지 않으면 502."""
    answer = await training_service.search(
        db, dataset_id=dataset_id, number=number, text=data.text, top=data.top
    )
    return SearchAnswerRead(
        text=answer.text,
        hits=[SearchHitRead(**vars(hit)) for hit in answer.hits],
        tokens=answer.tokens,
        cut=answer.cut,
        ms=answer.ms,
        max_len=answer.max_len,
        documents=answer.documents,
        documents_now=answer.documents_now,
        query_id=answer.query_id,
        split=answer.split,
    )


@router.get("/datasets/{dataset_id}/training/compare")
async def compare_trained_models(dataset_id: int, a: int, b: int, db: Db) -> ModelCompareRead:
    """두 버전 견주기(1위 기준 네 칸 · 부호 검정). 버전이 없으면 404, 같은 버전 · 다 학습하지 않음 · 데이터가 다르면 422."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    comparison = await comparing_service.compare(db, dataset_id=dataset_id, a=a, b=b)
    return ModelCompareRead.model_validate(comparison)


@router.get("/datasets/{dataset_id}/training/agreement")
async def trained_model_agreement(
    dataset_id: int,
    against: int,
    db: Db,
    numbers: Annotated[list[int], Query(max_length=comparing_service.MAX_AGREEMENT_VERSIONS)],
) -> list[ModelAgreementRead]:
    """버전들을 기준 버전과 견준다(리더보드의 권함). 기준 버전이 없으면 404, 다 학습하지 않았으면 422."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    results = await comparing_service.agreement(
        db, dataset_id=dataset_id, against=against, numbers=numbers
    )
    return [ModelAgreementRead.model_validate(result) for result in results]


@router.get("/datasets/{dataset_id}/training/items")
async def trained_model_items(
    dataset_id: int,
    db: Db,
    numbers: Annotated[list[int], Query(max_length=comparing_service.MAX_AGREEMENT_VERSIONS)],
    in_eval: Annotated[bool, Query(alias="eval")] = True,
    kind: TrainingItemFilter = "wrong",
    limit: Annotated[int, Query(ge=1, le=comparing_service.MAX_ITEM_PAGE)] = DEFAULT_PAGE_SIZE,
    offset: PageOffset = 0,
) -> ModelItemsRead:
    """버전들이 평가 질의마다 1위로 고른 문서(k/N · 판정 의심 · 흔들림). 버전이 없으면 404, 다 학습하지 않았거나
    데이터가 다르면 422."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    result = await comparing_service.items(
        db,
        dataset_id=dataset_id,
        numbers=numbers,
        in_eval=in_eval,
        kind=kind,
        limit=limit,
        offset=offset,
    )
    return ModelItemsRead(
        numbers=result.numbers,
        eval=result.in_eval,
        total=result.total,
        counts=result.counts,
        filtered_total=result.filtered_total,
        items=[ModelItemRead.model_validate(item) for item in result.items],
        labels=[LabelOptionRead(id=document_id, name=name) for document_id, name in result.labels],
    )


def _training_plan_read(plan: training_service.TrainingPlan) -> TrainingPlanRead:
    """학습 계획을 응답 모양으로."""
    return TrainingPlanRead(
        base_model=plan.base_model,
        base_ready=plan.base_ready,
        bases=[_base_model_read(model) for model in plan.bases],
        missing_packages=plan.missing_packages,
        train_queries=plan.train_queries,
        fact_queries=plan.fact_queries,
        dev_queries=plan.dev_queries,
        eval_queries=plan.eval_queries,
        documents=plan.documents,
        dropped=plan.dropped,
        negatives=plan.negatives,
        short_negatives=plan.short_negatives,
        synthetic_eval=plan.synthetic_eval,
        split_leaks=plan.split_leaks,
        splits=plan.splits,
        settings=TrainingSettingsRead(**vars(plan.settings)),
        auto=TrainingSettingsRead(**vars(plan.auto)),
        manual=plan.manual,
        device_auto={
            key: TrainingSettingsRead(**vars(value)) for key, value in plan.device_auto.items()
        },
        choices={key: list(values) for key, values in training_service.SETTING_CHOICES.items()},
        ranges={key: list(values) for key, values in training_service.SETTING_RANGES.items()},
        longest_query=plan.longest_query,
        longest_doc=plan.longest_doc,
        length_check=plan.length_check,
        tokens_by=plan.tokens_by,
        devices=[DeviceFitRead(**vars(row)) for row in plan.devices],
        has_base_score=plan.has_base_score,
        base_seconds=plan.base_seconds,
        data_key=plan.data_key,
        blocked=plan.blocked,
        keep_files=plan.keep_files,
        keep_files_range=list(system_training.KEEP_FILES_RANGE),
    )


def _base_model_read(model: base_models.BaseModel) -> BaseModelRead:
    """베이스 모델 한 줄."""
    return BaseModelRead(
        name=model.name,
        source=model.source,
        ready=model.ready,
        revision=model.revision,
        weight_bytes=model.weight_bytes,
        model_type=model.model_type,
        layers=model.layers,
        hidden=model.hidden,
        max_tokens=model.max_tokens,
    )


def _trained_model_read(model: TrainedModel) -> TrainedModelRead:
    """버전 한 줄. 체크포인트가 남아 있는지 함께 본다."""
    has_files = model.folder is not None and (get_settings().storage_path / model.folder).is_dir()
    return TrainedModelRead(
        number=model.number,
        status=model.status,
        score=model.score,
        kept=model.kept,
        base_model=model.base_model,
        device=model.device,
        settings=model.settings,
        metrics=model.metrics,
        train_count=model.train_count,
        eval_count=model.eval_count,
        has_files=has_files,
        error=model.error,
        data_key=model.data_key,
        created_at=model.created_at,
        started_at=model.started_at,
        finished_at=model.finished_at,
    )


def _answer_query_read(row: origins_service.AnswerQuery) -> AnswerQueryRead:
    return AnswerQueryRead(
        id=row.id,
        text=row.text,
        shape=row.shape,  # type: ignore[arg-type]
        pieces=row.pieces,
        origins=row.origins,
    )


def _origin_graph_read(graph: origins_service.OriginGraph) -> OriginGraphRead:
    return OriginGraphRead(
        origins=[
            GraphOriginRead(
                id=origin.id,
                title=origin.title,
                snippet=origin.snippet,
                origin_by=origin.origin_by,  # type: ignore[arg-type]
                group_key=origin.group_key,
                parts=origin.parts,
                attributes=origin.attributes,
                selected=origin.selected,
                hidden=origin.hidden,
            )
            for origin in graph.origins
        ],
        chunks=[
            GraphChunkRead(
                document=records_service.brief(chunk.document),
                origin=chunk.origin,
                order=chunk.order,
                body=chunk.body,
                mark=chunk.mark,  # type: ignore[arg-type]
                piece=chunk.piece,
                positives=chunk.positives,
            )
            for chunk in graph.chunks
        ],
        bodies=[
            GraphBodyRead(id=body.id, documents=body.documents, piece=body.piece)
            for body in graph.bodies
        ],
        hidden_documents=graph.hidden_documents,
        queries=[_answer_query_read(row) for row in graph.queries],
        query_total=graph.query_total,
        query=_answer_query_read(graph.query) if graph.query else None,
    )


# ---------- 평가 데이터 (모델 모드) ----------


@router.post("/datasets/{dataset_id}/eval-sets/preview")
async def preview_eval_file(dataset_id: int, data: EvalPreviewCreate, db: Db) -> EvalPreviewRead:
    """평가 데이터 미리 보기(칸 짐작 · 수 · 정답 종류마다 찾은 몫). 데이터셋 · 파일이 없으면 404, 읽을 수 없으면 422."""
    preview = await evaluating_service.preview_file(
        db,
        dataset_id=dataset_id,
        upload_id=data.upload_id,
        sheet=data.sheet,
        query_column=data.query_column,
        answer_column=data.answer_column,
    )
    parsed = preview.parsed
    return EvalPreviewRead(
        columns=parsed.columns,
        query_column=parsed.query_column,
        answer_column=parsed.answer_column,
        rows=parsed.rows,
        skipped=parsed.skipped,
        queries=len(parsed.queries),
        answers=sum(len(answers) for _query, answers in parsed.queries),
        sample=[EvalSampleRead(**row) for row in parsed.sample],
        kinds=[EvalKindRead(**vars(kind)) for kind in preview.kinds],
        suggested=preview.suggested,
    )


@router.post("/datasets/{dataset_id}/eval-sets", status_code=status.HTTP_201_CREATED)
async def create_eval_set(dataset_id: int, data: EvalSetCreate, db: Db) -> EvalSetRead:
    """평가 데이터 넣기(올린 파일은 지운다). 데이터셋 · 파일이 없으면 404, 칸 · 질의가 틀리면 422."""
    eval_set = await evaluating_service.create_eval_set(
        db,
        dataset_id=dataset_id,
        upload_id=data.upload_id,
        sheet=data.sheet,
        query_column=data.query_column,
        answer_column=data.answer_column,
        answer_by=data.answer_by,
    )
    return _eval_set_read(evaluating_service.EvalSetSummary(eval_set=eval_set, runs=[]))


@router.get("/datasets/{dataset_id}/eval-sets")
async def list_eval_sets(dataset_id: int, db: Db) -> list[EvalSetRead]:
    """데이터셋의 평가 데이터(새것부터)와 잰 기록. 데이터셋이 없으면 404."""
    summaries = await evaluating_service.list_eval_sets(db, dataset_id=dataset_id)
    return [_eval_set_read(summary) for summary in summaries]


@router.delete(
    "/datasets/{dataset_id}/eval-sets/{eval_set_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def delete_eval_set(dataset_id: int, eval_set_id: int, db: Db) -> None:
    """평가 데이터와 잰 기록 지우기. 없으면 404, 재는 중이면 409."""
    await evaluating_service.delete_eval_set(db, dataset_id=dataset_id, eval_set_id=eval_set_id)


@router.post(
    "/datasets/{dataset_id}/eval-sets/{eval_set_id}/runs", status_code=status.HTTP_202_ACCEPTED
)
async def start_eval_run(
    dataset_id: int, eval_set_id: int, data: EvalRunCreate, db: Db
) -> EvalRunRead:
    """평가 데이터를 로드한 버전으로 잰다(작업). 없으면 404, 검색 · 다 학습한 버전이 아니면 422,
    로드되어 있지 않거나 같은 버전으로 재는 중이면 409."""
    run = await evaluating_service.start_eval_run(
        db, dataset_id=dataset_id, eval_set_id=eval_set_id, number=data.number
    )
    return _eval_run_read(run, data.number)


@router.get("/datasets/{dataset_id}/eval-runs/{run_id}")
async def get_eval_run(dataset_id: int, run_id: int, db: Db) -> EvalRunRead:
    """잰 한 번(상태 · 점수). 없으면 404."""
    run, number = await evaluating_service.get_eval_run(db, dataset_id=dataset_id, run_id=run_id)
    return _eval_run_read(run, number)


@router.delete("/datasets/{dataset_id}/eval-runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_eval_run(dataset_id: int, run_id: int, db: Db) -> None:
    """잰 기록 하나 지우기. 없으면 404, 재는 중이면 409."""
    await evaluating_service.delete_eval_run(db, dataset_id=dataset_id, run_id=run_id)


@router.get("/datasets/{dataset_id}/eval-runs/{run_id}/results")
async def list_eval_results(
    dataset_id: int,
    run_id: int,
    db: Db,
    result: Annotated[Literal["all", "not_first", "miss", "missing"], Query()] = "all",
    limit: Annotated[int, Query(ge=1, le=evaluating_service.MAX_PAGE_SIZE)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EvalResultPageRead:
    """잰 한 번의 질의 결과(틀린 것 먼저) · 거르기마다 수. 없으면 404."""
    rows, total, counts = await evaluating_service.list_results(
        db, dataset_id=dataset_id, run_id=run_id, result=result, limit=limit, offset=offset
    )
    return EvalResultPageRead(
        rows=[_eval_result_read(row) for row in rows], total=total, counts=counts
    )


@router.get("/datasets/{dataset_id}/eval-runs/{run_id}/results/{eval_query_id}")
async def get_eval_result(
    dataset_id: int, run_id: int, eval_query_id: int, db: Db
) -> EvalResultDetailRead:
    """질의 하나의 결과 자세히(정답마다 순위 · 위 10, 맞는 정답 표시). 없으면 404."""
    detail = await evaluating_service.result_detail(
        db, dataset_id=dataset_id, run_id=run_id, eval_query_id=eval_query_id
    )
    return EvalResultDetailRead(
        **_eval_result_read(detail.row).model_dump(),
        hits=[EvalHitRead(**vars(hit)) for hit in detail.hits],
    )


def _eval_run_read(run: EvalRun, number: int) -> EvalRunRead:
    return EvalRunRead(
        id=run.id,
        eval_set_id=run.eval_set_id,
        number=number,
        status=run.status,
        error=run.error,
        metrics=run.metrics,
        created_at=run.created_at,
        finished_at=run.finished_at,
    )


def _eval_set_read(summary: evaluating_service.EvalSetSummary) -> EvalSetRead:
    item = summary.eval_set
    return EvalSetRead(
        id=item.id,
        name=item.name,
        answer_by=item.answer_by,
        columns=item.columns,
        query_count=item.query_count,
        answer_count=item.answer_count,
        created_at=item.created_at,
        runs=[_eval_run_read(run, number) for run, number in summary.runs],
    )


def _eval_result_read(row: evaluating_service.ResultRow) -> EvalResultRead:
    result = row.result
    return EvalResultRead(
        eval_query_id=result.eval_query_id,
        text=row.text,
        answers=row.answers,
        scored=result.scored,
        rank=result.rank,
        ndcg=result.ndcg,
        recall=result.recall,
        all_found=result.all_found,
        found=[EvalFoundRead(**item) for item in result.found],
        first_document_id=int(result.top[0][0]) if result.top else None,
    )


# ---------- 모델 평가 ----------


@router.get("/datasets/{dataset_id}/model-evals")
async def get_model_evals(dataset_id: int, db: Db) -> ModelEvalBoardRead:
    """모델 모드 평가 탭: 줄(버전 + 베이스) × 열(대상) 표 · 칸마다 가장 최근 점수 · 진행. 없으면 404."""
    return await model_evals_service.board(db, dataset_id=dataset_id)


@router.post("/datasets/{dataset_id}/model-evals/plan")
async def plan_model_evals(dataset_id: int, data: ModelEvalPlanCreate, db: Db) -> ModelEvalPlanRead:
    """고른 칸의 어림(평가 수 · 대상 · 항목 수 · 장치마다 맞음 · 시간). 없으면 404."""
    return await model_evals_service.plan(db, dataset_id=dataset_id, data=data)


@router.post("/datasets/{dataset_id}/model-evals", status_code=status.HTTP_202_ACCEPTED)
async def start_model_evals(dataset_id: int, data: ModelEvalCreate, db: Db) -> ModelEvalBoardRead:
    """고른 칸을 줄마다 평가 한 번으로 넣는다(로드 → 대상마다 재기 → 언로드). 없으면 404,
    없는 줄 · 대상 · 장치이거나 못 재는 줄이면 422, 같은 칸이 기다리거나 도는 중이거나 학습 중 GPU면 409."""
    await model_evals_service.start(db, dataset_id=dataset_id, data=data)
    return await model_evals_service.board(db, dataset_id=dataset_id)


@router.post("/model-evals/{eval_id}/stop")
async def stop_model_eval(eval_id: int, db: Db) -> ModelEvalBoardRead:
    """평가를 멈춘다(도는 중이면 학습 프로세스를 끝내 언로드). 없으면 404."""
    item = await evals_service.stop_eval(db, module=retrieval_service.MODULE_NAME, eval_id=eval_id)
    return await model_evals_service.board(db, dataset_id=item.dataset_id)


@router.get("/model-evals/scores/{score_id}")
async def get_model_eval_score(score_id: int, db: Db) -> ModelEvalScoreRead:
    """평가 칸 자세히(지표 · 사실 · 칸 · 틀린 것 먼저). 없으면 404."""
    return await model_evals_service.score_detail(db, score_id=score_id)


@router.get("/datasets/{dataset_id}/model-evals/options")
async def get_model_eval_options(dataset_id: int, db: Db) -> list[ModelEvalDatasetOptionRead]:
    """평가 표에 더할 데이터셋 밖 열 후보(다른 검색 데이터셋의 분할). 없으면 404."""
    return await model_evals_service.options(db, dataset_id=dataset_id)


@router.post("/datasets/{dataset_id}/model-evals/columns")
async def add_model_eval_column(
    dataset_id: int, data: ModelEvalColumnCreate, db: Db
) -> ModelEvalBoardRead:
    """평가 표에 데이터셋 밖 열을 더한다. 없는 데이터셋 · 분할이면 404, 이 데이터셋 · 검색이 아니면 422."""
    await model_evals_service.add_column(db, dataset_id=dataset_id, target=data.target)
    return await model_evals_service.board(db, dataset_id=dataset_id)


@router.delete("/datasets/{dataset_id}/model-evals/columns/{target}")
async def remove_model_eval_column(dataset_id: int, target: str, db: Db) -> ModelEvalBoardRead:
    """평가 표에서 데이터셋 밖 열을 뺀다(잰 점수는 남는다). 없으면 404."""
    await model_evals_service.remove_column(db, dataset_id=dataset_id, target=target)
    return await model_evals_service.board(db, dataset_id=dataset_id)
