"""에이전트 목록과 이력의 표시 범위."""

from tada.system import datasets, helper
from tada.system.models import HelperRunKind, HelperRunStatus


async def test_agent_progress_only_returns_latest_per_dataset_and_kind(db_session, client):
    ds = await datasets.create_dataset(db_session, module="retrieval", name="검색")
    other = await datasets.create_dataset(db_session, module="generation", name="대화")

    def run(dataset, status, kind=HelperRunKind.DATA):
        record = helper.new_run(
            module=dataset.module, dataset_id=dataset.id, model="private", steps=[], kind=kind
        )
        record.status = status
        db_session.add(record)
        return record

    run(ds, HelperRunStatus.ASKING)
    done = run(ds, HelperRunStatus.DONE)
    done.changed = 5
    done.held = 2
    training = run(ds, HelperRunStatus.RUNNING, HelperRunKind.TRAINING)
    pending = run(other, HelperRunStatus.ASKING)
    pending.permission = {"detail": "private"}
    await db_session.commit()

    url = "/api/v1/helper/latest"
    result = await client.get(url)
    assert result.status_code == 200
    assert "private" not in result.text
    assert [item["id"] for item in result.json()] == [pending.id, training.id]
    history = (await client.get(url, params={"dataset_id": ds.id})).json()
    assert [item["id"] for item in history] == [training.id, done.id]
    assert (history[1]["changed"], history[1]["held"]) == (5, 2)
    assert (await client.get(url, params={"dataset_id": 0})).status_code == 422
