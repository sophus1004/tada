"""분할 테스트: 가져오기의 원본 분할(이름 그대로) · 분할 계획 · 같은 글은 먼저 든 분할, 묶음째 옮기기,
누수 찾기 · 맞추기, 나누기(미리 보기 · 적용 · 되돌리기 · 방법 셋), 분할 만들기 · 이름 바꾸기 · 합치기 · 지우기,
학습의 자리(이름으로 짐작 · 고른 자리 · 검증은 학습 쪽 · 새 문장은 평가에 쓰지 않음 · 평가가 없으면 막기)."""

from fastapi import status
from sqlalchemy import select

from tada.modules.classification import service as classification_service
from tada.modules.classification import training
from tada.modules.classification.models import Record
from tada.modules.classification.schemas import FieldMappingCreate, ImportCreate
from tada.system import splits
from tada.system.models import ImportStatus, Split
from tests.modules.classification.helpers import Row, import_and_run
from tests.system.helpers import HF_REPO, huggingface_transport, place_default_base, upload

API = "/api/v1/classification"


def _file_import(upload_id: str, **overrides: object) -> ImportCreate:
    """새 데이터셋으로 파일을 가져오는 입력."""
    values: dict[str, object] = {
        "new_dataset_name": "분할 데이터",
        "source": "file",
        "upload_id": upload_id,
        "mapping": {"text": "text", "label": "label", "split": "split"},
    }
    values.update(overrides)
    return ImportCreate.model_validate(values)


async def _splits_by_text(db_session, dataset_id: int) -> dict[str, list[str]]:
    """글마다 분할 이름들 (넣은 차례)."""
    rows = await db_session.execute(
        select(Record.text, Split.name)
        .outerjoin(Split, Split.id == Record.split_id)
        .where(Record.dataset_id == dataset_id)
        .order_by(Record.id)
    )
    found: dict[str, list[str]] = {}
    for text, name in rows:
        found.setdefault(text, []).append(name)
    return found


def _many(count: int, *, split: str = "train") -> list[Row]:
    """라벨 둘에 고르게 나뉜 문장들."""
    return [
        Row(f"문장 {index}", "가" if index % 2 else "나", split=split) for index in range(count)
    ]


# ---------- 가져오기 ----------


async def test_import_keeps_source_split_names(db_session):
    # 준비: train · validation · test · 모르는 값 · 빈 칸
    content = (
        "text,label,split\n"
        "배송 언제 와요,배송,train\n"
        "환불해 주세요,환불,validation\n"
        "쿠폰이 안 돼요,쿠폰,test\n"
        "주문 취소요,주문,unlabeled\n"
        "교환할래요,교환,\n"
    ).encode()
    preview = await upload(db_session, "분할 칸.csv", content)

    # 실행
    finished = await import_and_run(db_session, _file_import(preview.upload_id))

    # 확인: 이름은 그대로, 빈 칸은 규칙의 분할(train · test), 분할 칸은 남는 칸에 없다
    assert finished.status == ImportStatus.DONE, finished.error
    found = await _splits_by_text(db_session, finished.dataset_id)
    assert found["배송 언제 와요"] == ["train"]
    assert found["환불해 주세요"] == ["validation"]
    assert found["쿠폰이 안 돼요"] == ["test"]
    assert found["주문 취소요"] == ["unlabeled"]
    record = await db_session.scalar(select(Record).where(Record.text == "교환할래요"))
    assert found["교환할래요"] == [splits.rule_name(record.text_hash)]
    assert "split" not in record.extra


async def test_import_without_split_column_keeps_the_same_text_in_one_split(db_session):
    # 준비: 같은 글이 세 번
    content = "text,label\n안녕,인사\n안녕,인사\n반가워,인사\n안녕,인사\n".encode()
    preview = await upload(db_session, "같은 글.csv", content)

    # 실행
    finished = await import_and_run(
        db_session, _file_import(preview.upload_id, mapping={"text": "text", "label": "label"})
    )

    # 확인
    found = await _splits_by_text(db_session, finished.dataset_id)
    assert len(set(found["안녕"])) == 1


async def test_added_data_follows_the_split_of_the_same_text_already_there(db_session):
    # 준비: 처음 가져올 때 '안녕'을 test에 두었다
    first = await upload(db_session, "하나.csv", "text,label,split\n안녕,인사,test\n".encode())
    created = await import_and_run(db_session, _file_import(first.upload_id))
    second = await upload(db_session, "둘.csv", "text,label,split\n안녕,인사,train\n".encode())

    # 실행: 같은 글을 train으로 더한다(분할 계획 기본: 같은 묶음 따름)
    await import_and_run(
        db_session,
        _file_import(second.upload_id, new_dataset_name=None, dataset_id=created.dataset_id),
    )

    # 확인: 먼저 든 분할(test)을 따른다
    found = await _splits_by_text(db_session, created.dataset_id)
    assert found["안녕"] == ["test", "test"]


async def test_added_data_can_go_to_an_existing_split_or_a_new_one(db_session):
    # 준비
    first = await upload(db_session, "하나.csv", "text,label,split\n안녕,인사,train\n".encode())
    created = await import_and_run(db_session, _file_import(first.upload_id))
    train_id = await db_session.scalar(
        select(Split.id).where(Split.dataset_id == created.dataset_id, Split.name == "train")
    )
    existing = await upload(
        db_session, "기존.csv", "text,label\n반가워,인사\n고마워,인사\n".encode()
    )
    fresh = await upload(db_session, "새.csv", "text,label\n잘가,인사\n".encode())

    # 실행: 기존 분할 하나로 · 새 분할 하나로
    for upload_id, plan in (
        (existing.upload_id, {"mode": "existing", "split_id": train_id}),
        (fresh.upload_id, {"mode": "new", "name": "11월 신규"}),
    ):
        await import_and_run(
            db_session,
            _file_import(
                upload_id,
                new_dataset_name=None,
                dataset_id=created.dataset_id,
                mapping={"text": "text", "label": "label"},
                split_plan=plan,
            ),
        )

    # 확인
    found = await _splits_by_text(db_session, created.dataset_id)
    assert found["반가워"] == ["train"]
    assert found["고마워"] == ["train"]
    assert found["잘가"] == ["11월 신규"]


async def test_import_huggingface_keeps_split_names(db_session):
    # 준비: train 둘(라벨 없는 줄 하나 빼고) · validation 하나, test는 없다
    data = ImportCreate(
        new_dataset_name="리뷰 감성",
        source="huggingface",
        repo=HF_REPO,
        config="default",
        mapping=FieldMappingCreate(text="text", label="label"),
    )

    # 실행
    finished = await import_and_run(db_session, data, transport=huggingface_transport())

    # 확인: 이름 그대로
    found = await _splits_by_text(db_session, finished.dataset_id)
    assert found == {"좋아요": ["train"], "별로예요": ["train"], "최고예요": ["validation"]}


# ---------- 옮기기 · 누수 ----------


async def test_moving_a_sentence_moves_its_same_text_group(client, make_dataset):
    # 준비
    made = await make_dataset(
        "옮기기",
        [
            Row("안녕", "인사", split="train"),
            Row("안녕", "인사", split="train"),
            Row("잘가", "인사"),
        ],
    )

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/records/bulk",
        json={
            "record_ids": [made.records[0].id],
            "action": "move_split",
            "split_id": made.splits["eval"],
        },
    )

    # 확인: 같은 글 둘이 함께 test로 간다 · 기록이 남고 되돌릴 수 있다
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"changed": 2}
    listed = await client.get(
        f"{API}/datasets/{made.dataset.id}/records", params={"split": str(made.splits["eval"])}
    )
    assert [item["text"] for item in listed.json()["items"]].count("안녕") == 2
    assert listed.json()["items"][0]["split_name"] == "test"
    summary = (await client.get(f"{API}/datasets/{made.dataset.id}/splits")).json()
    assert summary["logs"][0]["kind"] == "move"
    assert summary["logs"][0]["undoable"] is True


async def test_new_sentences_in_a_split_chosen_for_eval_are_left_out_of_eval(
    db_session, make_dataset
):
    # 준비: 에이전트가 만든 새 문장이 test 분할에 있다
    made = await make_dataset(
        "새 문장",
        _many(5)
        + [Row("새로 만든 문장", "가", split="eval"), Row("평가 문장", "나", split="eval")],
    )
    made.records[5].extra = dict(classification_service.NEW_SENTENCE_EXTRA)
    await db_session.commit()

    # 실행
    rows = await training.training_rows(db_session, dataset_id=made.dataset.id, folds=3)

    # 확인: 새 문장으로는 평가하지 않는다
    by_text = {row.text: row.split for row in rows}
    assert "새로 만든 문장" not in by_text
    assert by_text["평가 문장"] == -1


async def test_leaks_show_in_diagnosis_and_records_and_are_fixed_to_the_majority(
    client, make_dataset
):
    # 준비: 같은 글이 train 둘 · test 하나로 걸쳤다
    made = await make_dataset(
        "누수",
        [
            Row("배송 언제 와요", "배송", split="train"),
            Row("배송 언제 와요", "배송", split="train"),
            Row("배송 언제 와요", "배송", split="eval"),
            Row("환불해 주세요", "환불", split="eval"),
        ],
    )
    dataset = f"{API}/datasets/{made.dataset.id}"

    # 실행
    summary = await client.get(f"{dataset}/splits")
    overview = await client.get(f"{dataset}/overview")
    leaked = await client.get(f"{dataset}/records", params={"problem": "split_leak"})
    fixed = await client.post(f"{dataset}/splits/fix-leaks")

    # 확인: 한 묶음 · 세 문장이 걸쳤고, 맞추면 많은 분할(train)로 간다
    assert summary.json()["leak_groups"] == 1
    assert summary.json()["leak_items"] == 3
    assert summary.json()["grade"] == "warn"
    assert overview.json()["split"]["leak_records"] == 3
    assert "split_leak" in [problem["kind"] for problem in overview.json()["problems"]]
    assert leaked.json()["total"] == 3
    assert fixed.status_code == status.HTTP_200_OK
    counts = {split["name"]: split["count"] for split in fixed.json()["splits"]}
    assert (fixed.json()["leak_groups"], counts) == (0, {"train": 3, "test": 1})


# ---------- 나누기 ----------


async def test_carving_a_validation_split_by_label_share_previews_applies_and_undoes(
    client, make_dataset
):
    # 준비: train 200문장(라벨 둘 · 100씩)
    made = await make_dataset("떼기", _many(200))
    dataset = f"{API}/datasets/{made.dataset.id}"
    request = {
        "target": "from",
        "source_split_id": made.splits["train"],
        "outputs": [{"name": "validation", "share": 10}],
        "unit": "record",
        "method": "label_share",
        "seed": 7,
    }

    # 실행
    preview = await client.post(f"{dataset}/splits/preview", json=request)
    applied = await client.post(f"{dataset}/splits/apply", json=request)
    logs = applied.json()["logs"]
    undone = await client.post(f"{dataset}/splits/logs/{logs[0]['id']}/undo")

    # 확인: 라벨마다 10%(10 · 10)를 떼어 새 분할로, 되돌리면 모두 train으로 · 빈 새 분할은 지운다
    assert preview.status_code == status.HTTP_200_OK
    body = preview.json()
    after = {column["name"]: column["after"] for column in body["columns"]}
    assert after["validation"] == 20
    assert after["train"] == 180
    assert body["moved"] == 20
    rows = {row["name"]: row for row in body["breakdown"]["rows"]}
    assert all(
        sum(v for k, v in row["after"].items() if k.startswith("n")) == 10 for row in rows.values()
    )
    assert applied.status_code == status.HTTP_200_OK
    split_rows = {split["name"]: split for split in applied.json()["splits"]}
    assert split_rows["validation"]["count"] == 20
    assert logs[0]["kind"] == "split"
    assert undone.status_code == status.HTTP_200_OK
    names = {split["name"]: split["count"] for split in undone.json()["splits"]}
    assert names == {"train": 200, "test": 0}


async def test_redoing_all_with_random_shares_uses_groups_and_the_same_seed_twice(
    client, make_dataset
):
    # 준비: 같은 글이 둘씩 있는 문장 100개(묶음 50)
    rows = [Row(f"문장 {index // 2}", "가", split="train") for index in range(100)]
    made = await make_dataset("다시 나누기", rows)
    dataset = f"{API}/datasets/{made.dataset.id}"
    request = {
        "target": "all",
        "outputs": [
            {"split_id": made.splits["train"], "share": 80},
            {"split_id": made.splits["eval"], "share": 20},
        ],
        "unit": "group",
        "method": "random",
        "seed": 3,
    }

    # 실행
    first = await client.post(f"{dataset}/splits/preview", json=request)
    second = await client.post(f"{dataset}/splits/preview", json=request)

    # 확인: 묶음째라 누수가 없고 같은 시드는 같은 결과 · 문장 단위면 누수가 생길 수 있음을 함께 알린다
    assert first.json() == second.json()
    assert first.json()["leaks_after"] == 0
    assert set(first.json()["unit_leaks"]) == {"group", "record"}
    after = {column["name"]: column["after"] for column in first.json()["columns"]}
    assert after["test"] == 20


async def test_split_request_rejects_bad_inputs(client, make_dataset):
    # 준비
    made = await make_dataset("틀린 입력", _many(10))
    dataset = f"{API}/datasets/{made.dataset.id}"
    base = {"target": "all", "unit": "group", "method": "random"}

    # 실행
    taken = await client.post(
        f"{dataset}/splits/preview",
        json={**base, "outputs": [{"name": "train", "share": 50}]},
    )
    missing = await client.post(
        f"{dataset}/splits/preview", json={**base, "outputs": [{"split_id": 999_999}]}
    )
    counts = await client.post(
        f"{dataset}/splits/preview",
        json={
            **base,
            "method": "label_count",
            "outputs": [
                {"split_id": made.splits["eval"], "share": 10},
                {"split_id": made.splits["train"]},
            ],
        },
    )
    unit = await client.post(
        f"{dataset}/splits/preview",
        json={**base, "unit": "origin", "outputs": [{"split_id": made.splits["train"]}]},
    )
    column = await client.post(
        f"{dataset}/splits/preview",
        json={**base, "method": "column", "outputs": [{"split_id": made.splits["train"]}]},
    )

    # 확인
    assert taken.status_code == status.HTTP_409_CONFLICT
    assert missing.status_code == status.HTTP_404_NOT_FOUND
    assert counts.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert counts.json() == {"detail": splits.LABEL_COUNT_MESSAGE}
    assert unit.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    # 칸 값으로 나누기는 없다(방법은 비율 · 개수, 라벨별 체크)
    assert column.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


# ---------- 분할 줄 ----------


async def test_splits_can_be_created_renamed_merged_and_deleted(client, make_dataset):
    # 준비
    made = await make_dataset("분할 줄", _many(6))
    dataset = f"{API}/datasets/{made.dataset.id}"

    # 실행
    created = await client.post(f"{dataset}/splits", json={"name": "hard"})
    same_name = await client.post(f"{dataset}/splits", json={"name": "test"})
    renamed = await client.patch(
        f"{dataset}/splits/{created.json()['id']}", json={"name": "어려운"}
    )
    merged = await client.delete(
        f"{dataset}/splits/{made.splits['eval']}",
        params={"merge_into": made.splits["train"]},
    )
    deleted = await client.delete(f"{dataset}/splits/{made.splits['train']}")

    # 확인
    assert created.status_code == status.HTTP_201_CREATED
    assert same_name.status_code == status.HTTP_409_CONFLICT
    assert "어려운" in {split["name"] for split in renamed.json()["splits"]}
    assert {split["name"] for split in merged.json()["splits"]} == {"train", "어려운"}
    assert merged.json()["splits"][0]["count"] == 6
    assert deleted.json()["unassigned"] == 6
    assert [log["kind"] for log in deleted.json()["logs"][:2]] == ["delete", "merge"]


# ---------- 학습 ----------


async def test_training_is_blocked_when_there_is_no_eval_split(
    client, make_dataset, monkeypatch, tmp_path
):
    # 준비: 모두 train인 데이터셋 (바탕 모델 · 패키지는 있는 것처럼)
    from tada.system import training as system_training

    place_default_base(monkeypatch, tmp_path)
    monkeypatch.setattr(system_training, "missing_packages", list)
    made = await make_dataset("평가셋 없음", _many(40))

    # 실행
    state = await client.get(f"{API}/datasets/{made.dataset.id}/training")

    # 확인
    assert state.json()["plan"]["blocked"] == training.NO_EVAL_MESSAGE
    assert state.json()["plan"]["eval_rows"] == 0


async def test_training_rows_guess_roles_from_split_names(client, db_session, make_dataset):
    # 준비: train · test · dev(검증으로 짐작) · 모르는 이름(안 씀으로 짐작) · 분할 없음
    made = await make_dataset("이름 짐작", _many(5) + [Row("평가 문장", "가", split="eval")])
    dataset = f"{API}/datasets/{made.dataset.id}"
    dev = (await client.post(f"{dataset}/splits", json={"name": "dev"})).json()
    unused = (await client.post(f"{dataset}/splits", json={"name": "unused"})).json()
    made.records[0].split_id = dev["id"]
    made.records[1].split_id = unused["id"]
    made.records[2].split_id = None
    await db_session.commit()

    # 실행
    rows = await training.training_rows(db_session, dataset_id=made.dataset.id, folds=3)

    # 확인: dev는 폴드(분류는 검증을 학습 쪽에), test는 -1, 모르는 이름 · 분할 없음은 없다
    by_text = {row.text: row.split for row in rows}
    assert "문장 1" not in by_text and "문장 2" not in by_text
    assert by_text["문장 0"] >= 0
    assert by_text["평가 문장"] == -1
    assert len(rows) == 4


async def test_training_plan_lists_split_roles_guessed_from_names(
    client, make_dataset, monkeypatch, tmp_path
):
    # 준비: train 30 · test 10 · validation 분할 하나
    from tada.system import training as system_training

    place_default_base(monkeypatch, tmp_path)
    monkeypatch.setattr(system_training, "missing_packages", list)
    made = await make_dataset("자리", _many(30) + _many(10, split="eval"))
    dataset = f"{API}/datasets/{made.dataset.id}"
    await client.post(f"{dataset}/splits", json={"name": "validation"})

    # 실행
    plan = (await client.get(f"{dataset}/training/plan")).json()

    # 확인: 이름으로 자리를 짐작하고, 분류는 검증(validation)을 학습 자리에 둔다
    roles = {row["name"]: (row["role"], row["count"]) for row in plan["splits"]}
    assert roles == {"train": ("train", 30), "test": ("eval", 10), "validation": ("train", 0)}
    assert plan["eval_rows"] == 10


async def test_training_plan_follows_chosen_split_roles(
    client, db_session, make_dataset, monkeypatch, tmp_path
):
    # 준비: train 30 · test 10 · 분할 없는 문장 4
    from tada.system import training as system_training

    place_default_base(monkeypatch, tmp_path)
    monkeypatch.setattr(system_training, "missing_packages", list)
    made = await make_dataset("고른 자리", _many(30) + _many(10, split="eval") + _many(4))
    for record in made.records[-4:]:
        record.split_id = None
    await db_session.commit()
    dataset = f"{API}/datasets/{made.dataset.id}"
    train, test = made.splits["train"], made.splits["eval"]

    # 실행: 분할 없는 문장도 평가에 · test를 쓰지 않음 · 둘 다 평가(학습 없음)
    with_unassigned = await client.get(
        f"{dataset}/training/plan", params={"splits": [f"{train}:train", f"{test}:eval", "0:eval"]}
    )
    no_eval = await client.get(
        f"{dataset}/training/plan", params={"splits": [f"{train}:train", f"{test}:none"]}
    )
    no_train = await client.get(
        f"{dataset}/training/plan", params={"splits": [f"{train}:eval", f"{test}:eval"]}
    )

    # 확인
    assert with_unassigned.json()["eval_rows"] == 14
    assert with_unassigned.json()["splits"][-1] == {
        "id": None,
        "name": "분할 없음",
        "count": 4,
        "role": "eval",
    }
    assert no_eval.json()["blocked"] == training.NO_EVAL_MESSAGE
    assert no_train.json()["blocked"] == training.NO_TRAIN_MESSAGE


async def test_training_plan_rejects_wrong_split_roles(client, make_dataset):
    # 준비
    made = await make_dataset("틀린 자리", _many(10))
    plan = f"{API}/datasets/{made.dataset.id}/training/plan"
    train = made.splits["train"]

    # 실행
    unknown = await client.get(plan, params={"splits": ["999999:train"]})
    twice = await client.get(plan, params={"splits": [f"{train}:train", f"{train}:eval"]})
    dev = await client.get(plan, params={"splits": [f"{train}:dev"]})
    shape = await client.get(plan, params={"splits": ["학습"]})

    # 확인
    assert unknown.status_code == status.HTTP_404_NOT_FOUND
    assert twice.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert twice.json() == {"detail": splits.ROLE_TWICE_MESSAGE}
    assert dev.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert dev.json() == {"detail": splits.NO_DEV_ROLE_MESSAGE}
    assert shape.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_training_plan_counts_leaks_with_chosen_roles(
    client, db_session, make_dataset, monkeypatch, tmp_path
):
    # 준비: 같은 글이 train · test에 하나씩 (처음 자리로는 누수 1묶음)
    from tada.system import training as system_training

    place_default_base(monkeypatch, tmp_path)
    monkeypatch.setattr(system_training, "missing_packages", list)
    made = await make_dataset(
        "자리 누수",
        _many(30) + [Row("같은 글", "가", split="train"), Row("같은 글 ", "가", split="eval")],
    )
    dataset = f"{API}/datasets/{made.dataset.id}"
    train, test = made.splits["train"], made.splits["eval"]

    # 실행
    by_names = (await client.get(f"{dataset}/training/plan")).json()
    test_unused = (
        await client.get(
            f"{dataset}/training/plan", params={"splits": [f"{train}:train", f"{test}:none"]}
        )
    ).json()

    # 확인: test를 쓰지 않으면 그 분할과 걸친 묶음은 누수가 아니다
    assert by_names["split_leaks"] == 1
    assert test_unused["split_leaks"] == 0
