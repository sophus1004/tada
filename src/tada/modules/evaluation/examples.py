"""평가 모듈의 내장 예시 데이터: 상담 에이전트 실행 기록(문제 심음) · 사내 검색 에이전트 실행 기록(대조군).

- agent: 가상 쇼핑몰 상담 에이전트가 도구(주문 · 택배 · 상품 · 매장 · 취소 · 환불 · 주문 목록)를 부른 실행 기록.
  평가자 1의 정답과 일부 실행의 평가자 2 정답, 사용자 채점기 점수가 있다. 같은 과제 · 도구 호출 형식 · 판정 전 실행 ·
  평가자 갈림 · 실패 유형 쏠림을 심었고, 대조할 학습 데이터(agent.reference.jsonl)에 과제 몇 개를 그대로 · 말을 바꿔 넣었다.
  분석 · LLM이 있어야 보이는 근접 중복 과제 · 바꿔 쓴 겹침 · 사람 판정 오류 · 긴 답 편향은 정답지의 semantic에 적었다.
- search: 사내 규정 검색 에이전트. 문제를 심지 않았다.
심은 문제와 수는 example_data/<열쇠>.answers.json. 넣기는 보통 가져오기 길이다(학습 데이터는 같은 데이터셋에 두 번째 가져오기).
파일은 scripts/examples/build.py가 만든다.
"""

from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.schemas import FieldMappingCreate, ImportCreate
from tada.system import datasets as datasets_service
from tada.system import examples
from tada.system.exceptions import ConflictError, NotFoundError
from tada.system.models import Import, ImportSource
from tada.system.schemas import DatasetUpdate, ExampleRead

# 예시 파일 · 정답지를 두는 폴더 (패키지에 함께 묶인다)
EXAMPLE_DATA_DIR = Path(__file__).parent / "example_data"

EXAMPLES: tuple[examples.Example, ...] = (
    examples.Example(
        key="agent",
        name="예시 · 상담 에이전트 실행 기록",
        description="도구 호출 실행 · 사람 정답 두 평가자 · 채점기 점수 · 학습 데이터 대조 · 문제 심음",
        file_name="agent.jsonl",
    ),
    examples.Example(
        key="search",
        name="예시 · 사내 검색 에이전트",
        description="규정 검색 · 문서 읽기 실행 · 사람 정답 · 문제 없는 대조군",
        file_name="search.jsonl",
    ),
)

# 예시마다 대조할 학습 데이터 파일 (있으면 같은 데이터셋에 두 번째로 가져온다)
REFERENCE_FILES = {"agent": "agent.reference.jsonl"}

# 실행 기록의 필드 맞춤 (파일의 칸 이름)
RUNS_MAPPING = FieldMappingCreate(
    kind="runs",
    messages="messages",
    tools="tools",
    task_key="task_id",
    run_key="run_id",
    outcome="outcome",
    failed_step="failed_step",
    failure="failure",
    rater="rater",
    reason="reason",
)
MAPPINGS: dict[str, FieldMappingCreate] = {
    "agent": RUNS_MAPPING.model_copy(update={"judge_score": "judge_score"}),
    "search": RUNS_MAPPING,
}
REFERENCE_MAPPING = FieldMappingCreate(kind="reference", text="text")


async def list_examples(db: AsyncSession) -> list[ExampleRead]:
    """평가 예시 목록과 이미 넣은 데이터셋 번호."""
    return await examples.list_examples(
        db, module=evaluation_service.MODULE_NAME, folder=EXAMPLE_DATA_DIR, examples=EXAMPLES
    )


async def install_example(db: AsyncSession, *, key: str) -> Import:
    """예시를 새 데이터셋으로 가져오기 시작한다(작업을 넣는다). 학습 데이터가 있으면 같은 데이터셋에 이어 넣는다.

    없는 예시면 NotFoundError, 이미 넣었으면(같은 이름의 데이터셋) ConflictError.
    """
    example = examples.find_example(EXAMPLES, key=key)
    await examples.ensure_not_installed(db, module=evaluation_service.MODULE_NAME, example=example)
    upload_id = await examples.register_file(db, folder=EXAMPLE_DATA_DIR, example=example)
    import_row = await evaluation_service.create_import(
        db,
        data=ImportCreate(
            new_dataset_name=example.name,
            source=ImportSource.FILE,
            upload_id=upload_id,
            sheet=example.sheet,
            mapping=MAPPINGS[key],
        ),
    )
    await datasets_service.update_dataset(
        db, dataset_id=import_row.dataset_id, data=DatasetUpdate(description=example.description)
    )
    if key in REFERENCE_FILES:
        reference = examples.Example(
            key=f"{key}.reference",
            name=example.name,
            description=example.description,
            file_name=REFERENCE_FILES[key],
        )
        reference_upload = await examples.register_file(
            db, folder=EXAMPLE_DATA_DIR, example=reference
        )
        await evaluation_service.create_import(
            db,
            data=ImportCreate(
                dataset_id=import_row.dataset_id,
                source=ImportSource.FILE,
                upload_id=reference_upload,
                mapping=REFERENCE_MAPPING,
            ),
        )
    return import_row


async def install_all(db: AsyncSession) -> int:
    """넣지 않은 내장 예시를 모두 새 데이터셋으로 가져오기 시작한다(예시마다 커밋). 넣기 시작한 수.

    처음 실행할 때 작업 실행기가 부른다. 이미 넣은 예시(같은 이름의 데이터셋)나 파일이 없는 예시는 건너뛴다.
    """
    started = 0
    for example in EXAMPLES:
        try:
            await install_example(db, key=example.key)
        except (ConflictError, NotFoundError):
            await db.rollback()
            continue
        await db.commit()
        started += 1
    return started
