"""관리 프로세스 테스트: 기록 · 종료 요청, 자식 출력 거르기, 진행 알림 칸 · 한 줄씩 알리기, 자식에게 넘기는 환경 변수,
종료 요청이 오면 지켜보기를 멈춤, 작업 실행기 늘리기 · 줄이기 · 멈춘 번호만 다시 띄우기 · 함께 종료, 내장 모델 서버 맞추기."""

import io
import os
from collections.abc import Callable
from pathlib import Path

import psutil
import pytest
from rich.console import Console

from tada import supervisor
from tada.system import embedded_models, serving, workers
from tada.system.config import Settings
from tada.system.embedded_models import ModelChoice, ServerPhase, ServerState
from tada.system.models import ConnectionRole
from tada.system.terminal import Terminal


def _terminal() -> tuple[Terminal, io.StringIO]:
    buffer = io.StringIO()
    return Terminal(Console(file=buffer, width=120, color_system=None)), buffer


def _settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, storage_dir=tmp_path, port=8100)


def test_record_round_trip_and_alive_check(tmp_path: Path):
    # 준비: 이 프로세스를 관리 프로세스로 적는다
    settings = _settings(tmp_path)
    me = psutil.Process()
    record = supervisor.RunRecord(
        pid=me.pid, created=me.create_time(), port=8100, started_at=1.0, steps={"내장 DB": "18.6"}
    )

    # 실행
    supervisor.write_record(settings, record)
    found = supervisor.read_record(settings)

    # 확인: 같은 번호라도 만든 시각이 다르면 다른 프로세스로 본다
    assert found == record
    assert supervisor.is_alive(record)
    record.created -= 100
    assert not supervisor.is_alive(record)


def test_request_stop_is_seen_and_cleared(tmp_path: Path):
    # 준비
    settings = _settings(tmp_path)

    # 실행 · 확인
    assert not supervisor.stop_requested(settings)
    supervisor.request_stop(settings)
    assert supervisor.stop_requested(settings)
    supervisor.remove_record(settings)
    assert not supervisor.stop_requested(settings)


def test_watch_returns_when_stop_is_requested(tmp_path: Path):
    # 준비
    settings = _settings(tmp_path)
    supervisor.request_stop(settings)
    term, _buffer = _terminal()

    # 실행: 지켜볼 프로세스가 없어도 종료 요청에 바로 멈춘다
    stopped = supervisor._watch(
        {},
        supervisor.ModelServers(),
        settings=settings,
        term=term,
        output=supervisor.ChildOutput(term),
    )

    # 확인
    assert stopped is None


def test_tada_processes_skips_this_process():
    # 확인: 테스트 프로세스 자신은 TADA 프로세스로 잡지 않는다
    assert all(process.pid != os.getpid() for process in supervisor.tada_processes(port=8100))


def test_child_output_hides_model_server_lines_and_info_until_ready():
    # 준비
    term, buffer = _terminal()
    output = supervisor.ChildOutput(term)

    # 실행
    output._show("임베딩 모델", "[임베딩 모델] 오류: 모델 파일을 받지 못했습니다")
    output._show("API", "[API] 확인을 마쳤습니다.")
    output._show("API", "[API] 경고: 느립니다")
    output.show_info = True
    output._show("작업 실행기", "[작업 실행기] 가져오기 끝")

    # 확인: 모델 서버의 줄은 로그 파일에만, 정보 줄은 실행된 뒤에만
    lines = buffer.getvalue().splitlines()
    assert [line[10:] for line in lines] == ["API       경고  느립니다", "작업      가져오기 끝"]


def test_report_key_moves_every_quarter_while_verifying():
    # 준비
    def verifying(done: int) -> ServerState:
        return ServerState(phase=ServerPhase.VERIFYING, done_bytes=done, total_bytes=100)

    # 확인
    assert supervisor.report_key(verifying(5)) == supervisor.report_key(verifying(24))
    assert supervisor.report_key(verifying(24)) != supervisor.report_key(verifying(25))
    assert supervisor.report_key(ServerState(phase=ServerPhase.READY)) == (ServerPhase.READY, 0)
    assert supervisor.report_key(None) == (None, 0)


def test_child_env_asks_for_utf8_output():
    # 실행
    env = supervisor.child_env()

    # 확인
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["PYTHONUNBUFFERED"] == "1"


def test_report_models_tells_each_change_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 준비: 모델 서버가 불러오는 중 → 준비됨으로 바뀐다
    answers = iter(
        [
            ServerState(phase=ServerPhase.LOADING, device="mps"),
            ServerState(phase=ServerPhase.LOADING, device="mps"),
            ServerState(phase=ServerPhase.READY, device="mps"),
        ]
    )
    monkeypatch.setattr(embedded_models, "probe_server", lambda _port: next(answers))
    models = supervisor.ModelServers()
    models.spawned[ConnectionRole.EMBEDDING] = None  # type: ignore[assignment]
    models.device_texts[ConnectionRole.EMBEDDING] = "Apple GPU"
    term, buffer = _terminal()

    # 실행: 세 번 묻는다
    for _ in range(3):
        supervisor.report_models(models, settings=_settings(tmp_path), term=term)

    # 확인: 같은 단계는 한 번만, 준비됨에는 장치와 걸린 시간
    lines = [line[10:] for line in buffer.getvalue().splitlines()]
    assert lines[0] == "임베딩    불러오는 중 · mps"
    assert lines[1].startswith("임베딩    준비됨 · mps · ")
    assert len(lines) == 2


def test_report_models_tells_failure_as_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 준비
    failed = ServerState(phase=ServerPhase.FAILED, detail="GPU 2번이 없습니다 · 이 PC의 GPU 1개")
    monkeypatch.setattr(embedded_models, "probe_server", lambda _port: failed)
    models = supervisor.ModelServers()
    models.spawned[ConnectionRole.DECISION_MODEL] = None  # type: ignore[assignment]
    models.device_texts[ConnectionRole.DECISION_MODEL] = "GPU 2"
    term, buffer = _terminal()

    # 실행
    supervisor.report_models(models, settings=_settings(tmp_path), term=term)

    # 확인
    assert (
        buffer.getvalue().splitlines()[0][10:]
        == "판정 모델 오류  GPU 2번이 없습니다 · 이 PC의 GPU 1개"
    )


# ---------- 작업 실행기 늘리기 · 줄이기 · 다시 띄우기 ----------


class _FakeWorker:
    """가짜 작업 실행기 프로세스: 종료하라고 하면 하던 작업이 끝난 것으로 치고 code로 끝난다."""

    def __init__(self, slot: int) -> None:
        self.slot = slot
        self.code: int | None = None
        self.asked_to_stop = False

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.asked_to_stop = True

    def send_signal(self, _signum: int) -> None:
        self.asked_to_stop = True


def _fake_spawns(monkeypatch: pytest.MonkeyPatch) -> list[_FakeWorker]:
    spawned: list[_FakeWorker] = []

    def spawn(slot: int, **_kwargs: object) -> _FakeWorker:
        worker = _FakeWorker(slot)
        spawned.append(worker)
        return worker

    monkeypatch.setattr(supervisor, "_spawn_worker", spawn)
    return spawned


def _pool_kwargs(tmp_path: Path) -> dict:
    term, _buffer = _terminal()
    return {
        "env": {},
        "output": supervisor.ChildOutput(term),
        "settings": _settings(tmp_path),
    }


def test_sync_pool_spawns_missing_slots_and_drains_extra_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    spawned = _fake_spawns(monkeypatch)
    pool = supervisor.WorkerPool()
    kwargs = _pool_kwargs(tmp_path)

    # 실행: 넷으로 띄우고 둘로 줄인다
    supervisor.sync_pool(pool, count=4, **kwargs)
    supervisor.sync_pool(pool, count=2, **kwargs)

    # 확인: 3 · 4에만 종료하라고 알리고, 끝날 때까지 '끝나면 종료'로 둔다
    assert [worker.slot for worker in spawned] == [1, 2, 3, 4]
    assert [worker.asked_to_stop for worker in spawned] == [False, False, True, True]
    assert pool.states[3] is workers.SlotState.DRAINING
    assert workers.read_pool_state(kwargs["settings"]) == {
        1: workers.SlotState.STARTING,
        2: workers.SlotState.STARTING,
        3: workers.SlotState.DRAINING,
        4: workers.SlotState.DRAINING,
    }


def test_reap_workers_keeps_drained_slot_stopped_and_respawns_it_when_count_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 넷 → 셋으로 줄였고, 4가 하던 작업을 끝내고 종료했다
    spawned = _fake_spawns(monkeypatch)
    pool = supervisor.WorkerPool()
    kwargs = _pool_kwargs(tmp_path)
    term, _buffer = _terminal()
    supervisor.sync_pool(pool, count=4, **kwargs)
    supervisor.sync_pool(pool, count=3, **kwargs)
    spawned[3].code = 0

    # 실행
    supervisor.reap_workers(pool, term=term, **kwargs)
    stopped = pool.states[4]
    supervisor.sync_pool(pool, count=4, **kwargs)

    # 확인: 줄여서 끝난 번호는 다시 띄우지 않다가, 수를 늘리면 다시 띄운다
    assert stopped is workers.SlotState.STOPPED
    assert [worker.slot for worker in spawned] == [1, 2, 3, 4, 4]


def test_reap_workers_respawns_crashed_slot_until_it_crashes_too_often(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    spawned = _fake_spawns(monkeypatch)
    pool = supervisor.WorkerPool()
    kwargs = _pool_kwargs(tmp_path)
    term, buffer = _terminal()
    supervisor.sync_pool(pool, count=2, **kwargs)

    # 실행: 실행기 2가 거듭 멈춘다
    for _ in range(supervisor.MAX_RESTARTS):
        latest = next(worker for worker in reversed(spawned) if worker.slot == 2)
        latest.code = 1
        supervisor.reap_workers(pool, term=term, **kwargs)

    # 확인: 한도까지는 그 번호만 다시 띄우고, 넘으면 두고 알린다. 실행기 1은 그대로다.
    assert [worker.slot for worker in spawned].count(2) == supervisor.MAX_RESTARTS
    assert pool.states[2] is workers.SlotState.FAILED
    assert 2 not in pool.spawned and 1 in pool.spawned
    assert "다시 띄우지 않습니다" in buffer.getvalue()
    supervisor.sync_pool(pool, count=2, **kwargs)
    assert [worker.slot for worker in spawned].count(2) == supervisor.MAX_RESTARTS


def test_stop_asks_all_workers_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 준비
    spawned = _fake_spawns(monkeypatch)
    pool = supervisor.WorkerPool()
    supervisor.sync_pool(pool, count=3, **_pool_kwargs(tmp_path))
    for worker in spawned:
        worker.wait = lambda timeout=None: 0  # type: ignore[attr-defined]
    term, _buffer = _terminal()

    # 실행
    supervisor._stop({}, term, pool=pool)

    # 확인
    assert all(worker.asked_to_stop for worker in spawned)
    assert pool.spawned == {}


# ---------- 로드한 버전의 모델 서버 ----------


def _trained_spec(loaded_id: int, port: int) -> dict:
    return {
        "loaded_id": loaded_id,
        "port": port,
        "device": "mps",
        "folder": f"/tmp/model-{loaded_id}",
        "max_len": 24,
        "name": f"고객 문의 #{loaded_id}",
    }


def test_sync_trained_spawns_wanted_servers_stops_unloaded_ones_and_keeps_crashed_ones_down(
    tmp_path: Path,
):
    # 준비: 가짜 프로세스를 띄우는 함수(받은 인자를 적는다)
    spawned: list[tuple[_FakeWorker, tuple[str, ...]]] = []

    def spawn(_module: str, *args: str, **_kwargs: object) -> _FakeWorker:
        process = _FakeWorker(len(spawned) + 1)
        spawned.append((process, args))
        return process

    trained = supervisor.TrainedServers()
    kwargs = _pool_kwargs(tmp_path)
    settings = kwargs["settings"]

    # 실행: 둘을 로드하고 → 하나가 멈추고 → 다른 하나를 언로드한다
    supervisor.sync_trained(
        trained,
        wanted={1: _trained_spec(1, 8110), 2: _trained_spec(2, 8111)},
        spawn=spawn,
        **kwargs,
    )
    first_state = serving.read_server_state(settings)
    spawned[0][0].code = 1
    supervisor.sync_trained(
        trained,
        wanted={1: _trained_spec(1, 8110), 2: _trained_spec(2, 8111)},
        spawn=spawn,
        **kwargs,
    )
    crashed_state = serving.read_server_state(settings)
    supervisor.sync_trained(trained, wanted={1: _trained_spec(1, 8110)}, spawn=spawn, **kwargs)

    # 확인: 인자로 포트 · 장치 · 폴더 · 최대 길이를 넘기고, 멈춘 서버는 다시 띄우지 않으며, 언로드한 서버엔 종료를 알린다
    assert spawned[0][1][:4] == ("trained", "--loaded-id", "1", "--port")
    assert "--max-len" in spawned[0][1] and "24" in spawned[0][1]
    assert first_state == {1: True, 2: True}
    assert crashed_state == {1: False, 2: True}
    assert len(spawned) == 2
    assert spawned[1][0].asked_to_stop
    assert serving.read_server_state(settings) == {1: False}


# ---------- 내장 모델 서버 맞추기 ----------

BGE_CPU = ModelChoice(ConnectionRole.EMBEDDING, device="cpu")
BGE_MPS = ModelChoice(ConnectionRole.EMBEDDING, device="mps")
D1_CPU = ModelChoice(ConnectionRole.DECISION_MODEL, device="cpu", key="d1-2b")
D1 = ModelChoice(ConnectionRole.DECISION_MODEL, device="mps", key="d1-2b")


def _model_spawns() -> tuple[list[tuple[_FakeWorker, str]], Callable[..., _FakeWorker]]:
    """가짜 모델 서버를 띄우는 함수와 띄운 서버들(프로세스, 역할)."""
    spawned: list[tuple[_FakeWorker, str]] = []

    def spawn(_module: str, role: str, **_kwargs: object) -> _FakeWorker:
        process = _FakeWorker(len(spawned) + 1)
        spawned.append((process, role))
        return process

    return spawned, spawn


def test_sync_models_spawns_wanted_and_stops_unloaded_server(tmp_path: Path):
    # 준비
    spawned, spawn = _model_spawns()
    models = supervisor.ModelServers()
    kwargs = _pool_kwargs(tmp_path)

    # 실행: 로드하고 → 언로드한다
    supervisor.sync_models(
        models, wanted={ConnectionRole.EMBEDDING: BGE_CPU}, spawn=spawn, **kwargs
    )
    loaded_state = serving.read_embedded_state(kwargs["settings"])
    supervisor.sync_models(models, wanted={}, spawn=spawn, **kwargs)

    # 확인
    assert [role for _process, role in spawned] == ["embedding"]
    assert loaded_state == {"embedding": True}
    assert spawned[0][0].asked_to_stop
    assert serving.read_embedded_state(kwargs["settings"]) == {}


def test_sync_models_waits_for_old_server_before_spawning_on_same_port(tmp_path: Path):
    # 준비: d1-2B가 cpu에서 돈다
    spawned, spawn = _model_spawns()
    models = supervisor.ModelServers()
    kwargs = _pool_kwargs(tmp_path)
    role = ConnectionRole.DECISION_MODEL
    supervisor.sync_models(models, wanted={role: D1_CPU}, spawn=spawn, **kwargs)

    # 실행: mps로 바꾼다 → 앞 서버가 끝나기 전 · 끝난 뒤
    supervisor.sync_models(models, wanted={role: D1}, spawn=spawn, **kwargs)
    count_while_stopping = len(spawned)
    spawned[0][0].code = 0
    supervisor.sync_models(models, wanted={role: D1}, spawn=spawn, **kwargs)

    # 확인: 역할마다 포트가 하나라 앞 서버가 끝난 뒤에 띄운다
    assert spawned[0][0].asked_to_stop
    assert count_while_stopping == 1
    assert len(spawned) == 2
    assert models.choices[role] == D1


def test_sync_models_restarts_server_when_device_changes(tmp_path: Path):
    # 준비
    spawned, spawn = _model_spawns()
    models = supervisor.ModelServers()
    kwargs = _pool_kwargs(tmp_path)
    role = ConnectionRole.EMBEDDING
    supervisor.sync_models(models, wanted={role: BGE_CPU}, spawn=spawn, **kwargs)

    # 실행
    supervisor.sync_models(models, wanted={role: BGE_MPS}, spawn=spawn, **kwargs)
    spawned[0][0].code = 0
    supervisor.sync_models(models, wanted={role: BGE_MPS}, spawn=spawn, **kwargs)

    # 확인
    assert len(spawned) == 2
    assert models.choices[role] == BGE_MPS


def test_sync_models_keeps_crashed_server_down_until_unloaded(tmp_path: Path):
    # 준비: 서버가 멈췄다
    spawned, spawn = _model_spawns()
    models = supervisor.ModelServers()
    kwargs = _pool_kwargs(tmp_path)
    role = ConnectionRole.EMBEDDING
    term, _buffer = _terminal()
    supervisor.sync_models(models, wanted={role: BGE_CPU}, spawn=spawn, **kwargs)
    spawned[0][0].code = 1
    supervisor.reap_models(models, output=kwargs["output"], term=term)

    # 실행: 같은 것을 원해도 다시 띄우지 않고 → 언로드했다 로드하면 띄운다
    supervisor.sync_models(models, wanted={role: BGE_CPU}, spawn=spawn, **kwargs)
    crashed_state = serving.read_embedded_state(kwargs["settings"])
    count_after_crash = len(spawned)
    supervisor.sync_models(models, wanted={}, spawn=spawn, **kwargs)
    supervisor.sync_models(models, wanted={role: BGE_CPU}, spawn=spawn, **kwargs)

    # 확인
    assert crashed_state == {"embedding": False}
    assert count_after_crash == 1
    assert len(spawned) == 2


def test_forget_unloaded_drops_failed_model_and_keeps_loaded_one(tmp_path: Path):
    # 준비: 임베딩은 로드됨, 판정 모델은 실패. 둘 다 원하는 상태에 적혀 있다
    _spawned, spawn = _model_spawns()
    models = supervisor.ModelServers()
    kwargs = _pool_kwargs(tmp_path)
    settings = kwargs["settings"]
    wanted = {ConnectionRole.EMBEDDING: BGE_CPU, ConnectionRole.DECISION_MODEL: D1}
    for choice in wanted.values():
        embedded_models.save_choice(settings, choice.role, choice)
    supervisor.sync_models(models, wanted=wanted, spawn=spawn, **kwargs)
    phases = {
        embedded_models.model_port(settings, ConnectionRole.EMBEDDING): ServerPhase.READY,
        embedded_models.model_port(settings, ConnectionRole.DECISION_MODEL): ServerPhase.FAILED,
    }

    # 실행
    supervisor.forget_unloaded(
        models, settings=settings, probe=lambda port: ServerState(phase=phases[port])
    )

    # 확인: 다음 실행에는 로드되어 있던 임베딩만 다시 로드한다
    assert embedded_models.load_choices(settings) == {ConnectionRole.EMBEDDING: BGE_CPU}


def test_forget_unloaded_drops_crashed_model_and_keeps_loading_one(tmp_path: Path):
    # 준비: 임베딩 서버는 멈췄고, 판정 모델은 아직 불러오는 중이다
    spawned, spawn = _model_spawns()
    models = supervisor.ModelServers()
    kwargs = _pool_kwargs(tmp_path)
    settings = kwargs["settings"]
    term, _buffer = _terminal()
    wanted = {ConnectionRole.EMBEDDING: BGE_CPU, ConnectionRole.DECISION_MODEL: D1}
    for choice in wanted.values():
        embedded_models.save_choice(settings, choice.role, choice)
    supervisor.sync_models(models, wanted=wanted, spawn=spawn, **kwargs)
    spawned[0][0].code = 1
    supervisor.reap_models(models, output=kwargs["output"], term=term)

    # 실행
    supervisor.forget_unloaded(
        models, settings=settings, probe=lambda _port: ServerState(phase=ServerPhase.LOADING)
    )

    # 확인: 사람이 로드하라고 한 것(불러오는 중)은 남긴다
    assert embedded_models.load_choices(settings) == {ConnectionRole.DECISION_MODEL: D1}
