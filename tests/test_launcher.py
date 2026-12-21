"""런처 테스트: 로드해 둔 모델 살피기(장치 · 파일 · 패키지가 없으면 언로드), 앞서 남은 모델 서버 종료 · 다른 프로그램이면 멈춤,
종료(stop) · 상태(status) · 로그 줄 · 이미 실행 중일 때."""

import io
from pathlib import Path

import pytest
from rich.console import Console

from tada import launcher, supervisor
from tada.system import embedded_models
from tada.system.config import Settings
from tada.system.devices import Device
from tada.system.embedded_models import ModelChoice, ServerPhase, ServerState
from tada.system.exceptions import StartupError
from tada.system.models import ConnectionRole
from tada.system.terminal import Terminal

CPU = Device("cpu", "CPU", "8코어")
GPU = Device("cuda:0", "GPU 0", "RTX 4090")


def _terminal() -> tuple[Terminal, io.StringIO]:
    buffer = io.StringIO()
    return Terminal(Console(file=buffer, width=120, color_system=None)), buffer


def _settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, storage_dir=tmp_path, port=8100)


def _ready(monkeypatch: pytest.MonkeyPatch, *, files: bool = True, missing: tuple = ()) -> None:
    """모델 파일 · 패키지가 있는 것처럼 한다."""
    monkeypatch.setattr(embedded_models, "has_files", lambda _settings, _model: files)
    monkeypatch.setattr(embedded_models, "missing_packages", lambda _models: list(missing))


def test_usable_choices_is_empty_before_first_load(tmp_path: Path):
    # 준비
    term, buffer = _terminal()

    # 실행
    choices = launcher._usable_choices(_settings(tmp_path), term, found=[CPU])

    # 확인: 처음에는 아무것도 묻지 않고 로드하지 않는다
    assert choices == []
    assert buffer.getvalue() == ""


def test_usable_choices_keeps_model_on_same_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 준비
    settings = _settings(tmp_path)
    embedding = ModelChoice(ConnectionRole.EMBEDDING, device="cuda:0")
    embedded_models.save_choice(settings, ConnectionRole.EMBEDDING, embedding)
    _ready(monkeypatch)
    term, _buffer = _terminal()

    # 실행
    choices = launcher._usable_choices(settings, term, found=[GPU, CPU])

    # 확인
    assert choices == [embedding]


def test_usable_choices_unloads_model_whose_device_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 로드해 둔 GPU 1이 이제 없다
    settings = _settings(tmp_path)
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cuda:1")
    embedded_models.save_choice(settings, ConnectionRole.EMBEDDING, choice)
    _ready(monkeypatch)
    term, buffer = _terminal()

    # 실행
    choices = launcher._usable_choices(settings, term, found=[GPU, CPU])

    # 확인: 말없이 다른 장치로 바꾸지 않고 언로드한다
    assert choices == []
    assert embedded_models.load_choices(settings) == {}
    assert "장치(cuda:1)가 이 PC에 없습니다 · 로드하지 않습니다" in buffer.getvalue()


@pytest.mark.parametrize(
    ("files", "missing", "problem"),
    [
        (False, (), "모델 파일이 없습니다"),
        (True, ("torch",), "모델 패키지가 없습니다(torch)"),
    ],
)
def test_usable_choices_unloads_model_without_files_or_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: bool, missing: tuple, problem: str
):
    # 준비
    settings = _settings(tmp_path)
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cpu")
    embedded_models.save_choice(settings, ConnectionRole.EMBEDDING, choice)
    _ready(monkeypatch, files=files, missing=missing)
    term, buffer = _terminal()

    # 실행
    choices = launcher._usable_choices(settings, term, found=[CPU])

    # 확인
    assert choices == []
    assert problem in buffer.getvalue()


def test_clear_leftovers_does_nothing_when_ports_are_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    monkeypatch.setattr(supervisor, "is_port_in_use", lambda _port: False)
    term, buffer = _terminal()

    # 실행
    launcher._clear_leftovers(
        _settings(tmp_path), [ModelChoice(ConnectionRole.EMBEDDING, device="cpu")], term
    )

    # 확인
    assert buffer.getvalue() == ""


def test_clear_leftovers_stops_leftover_model_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 앞서 강제로 끝나 서버 하나가 남아 있다(종료하라고 하면 포트가 빈다)
    settings = _settings(tmp_path)
    port = embedded_models.model_port(settings, ConnectionRole.DECISION_MODEL)
    stopped: list[int] = []
    monkeypatch.setattr(
        supervisor, "is_port_in_use", lambda checked: checked == port and not stopped
    )
    leftover = ServerState(phase=ServerPhase.READY, model="laya", pid=4321)
    monkeypatch.setattr(embedded_models, "probe_server", lambda _port: leftover)
    monkeypatch.setattr(launcher, "_stop_pid", stopped.append)
    term, buffer = _terminal()

    # 실행: 로드해 둔 것이 없어도 남은 서버는 정리한다
    launcher._clear_leftovers(settings, [], term)

    # 확인
    assert stopped == [4321]
    assert "앞서 남은 모델 서버 · 종료했습니다" in buffer.getvalue()


def test_clear_leftovers_skips_other_program_on_unused_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 내장 모델을 로드하지 않았으면 그 포트의 다른 프로그램은 막지 않는다
    monkeypatch.setattr(supervisor, "is_port_in_use", lambda _port: True)
    monkeypatch.setattr(embedded_models, "probe_server", lambda _port: None)
    term, buffer = _terminal()

    # 실행
    launcher._clear_leftovers(_settings(tmp_path), [], term)

    # 확인
    assert buffer.getvalue() == ""


def test_clear_leftovers_stops_when_other_program_uses_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    monkeypatch.setattr(supervisor, "is_port_in_use", lambda _port: True)
    monkeypatch.setattr(embedded_models, "probe_server", lambda _port: None)
    term, _buffer = _terminal()

    # 실행
    with pytest.raises(StartupError) as caught:
        launcher._clear_leftovers(
            _settings(tmp_path), [ModelChoice(ConnectionRole.EMBEDDING, device="cpu")], term
        )

    # 확인
    assert caught.value.message.startswith("8101 포트를 다른 프로그램이 쓰고 있습니다.")


def test_stop_command_says_not_running_when_nothing_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 기록도 남은 프로세스도 없다
    monkeypatch.setattr(supervisor, "tada_processes", lambda *, port: [])
    term, buffer = _terminal()

    # 실행
    code = launcher.stop_command(_settings(tmp_path), term)

    # 확인
    assert code == 0
    assert buffer.getvalue().strip().endswith("실행 중이 아닙니다")


def test_stop_command_asks_supervisor_and_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 준비: 관리 프로세스가 살아 있다가 종료 요청을 받고 끝난다
    settings = _settings(tmp_path)
    supervisor.write_record(
        settings, supervisor.RunRecord(pid=1, created=0.0, port=8100, started_at=0.0)
    )
    answers = iter([True, True, False])
    monkeypatch.setattr(supervisor, "is_alive", lambda _record: next(answers, False))
    term, buffer = _terminal()

    # 실행
    launcher.stop_command(settings, term)

    # 확인: 종료 요청 파일을 남기고, 끝나기를 기다려 알린다
    assert supervisor.stop_requested(settings)
    assert "TADA를 종료했습니다" in buffer.getvalue()


def test_stop_command_cleans_up_leftovers_without_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 창을 닫아 관리 프로세스 없이 API 서버가 남았다
    stopped: list[object] = []
    monkeypatch.setattr(supervisor, "tada_processes", lambda *, port: ["API 서버"])
    monkeypatch.setattr(supervisor, "stop_leftovers", lambda found: stopped.extend(found) or 1)
    term, buffer = _terminal()

    # 실행
    launcher.stop_command(_settings(tmp_path), term)

    # 확인
    assert stopped == ["API 서버"]
    assert "남아 있던 TADA를 정리했습니다" in buffer.getvalue()


def test_status_command_says_not_running_and_last_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 지난번에 실행하지 못한 기록이 남아 있다(관리 프로세스는 없다)
    settings = Settings(_env_file=None, storage_dir=tmp_path, port=_free_port())
    record = supervisor.RunRecord(pid=1, created=0.0, port=settings.port, started_at=0.0)
    record.state = supervisor.FAILED
    record.message = "5432 포트를 다른 프로그램이 씁니다"
    supervisor.write_record(settings, record)
    monkeypatch.setattr(supervisor, "is_alive", lambda _record: False)
    monkeypatch.setattr(supervisor, "tada_processes", lambda *, port: [])
    term, buffer = _terminal()

    # 실행
    launcher.status_command(settings, term)

    # 확인
    output = buffer.getvalue()
    assert "지난번에 실행하지 못했습니다 · 5432 포트를 다른 프로그램이 씁니다" in output
    assert output.strip().endswith("실행 중이 아닙니다 · 실행: uv run tada")


def test_model_status_reads_readyz_rows():
    # 확인
    assert launcher._model_status(
        {"role": "embedding", "embedded": "bge-m3", "state": "ok", "device": "mps", "detail": ""}
    ) == ("임베딩 · 내장", "mps · 준비됨")
    assert launcher._model_status(
        {
            "role": "decision_model",
            "embedded": "laya",
            "state": "verifying",
            "device": None,
            "done_bytes": 1024**3,
            "total_bytes": 2 * 1024**3,
        }
    ) == ("판정 모델 · 내장", "파일 확인 중 50%")
    assert launcher._model_status({"role": "llm", "embedded": None, "state": "off"}) == (
        "LLM",
        "미연결",
    )


def test_uptime_text_uses_hours_and_minutes():
    # 확인
    assert launcher._uptime_text(3 * 3600 + 12 * 60 + 5) == "3시간 12분"
    assert launcher._uptime_text(12 * 60 + 5) == "12분"
    assert launcher._uptime_text(40) == "40초"


def test_log_text_colors_level_and_keeps_other_lines():
    # 실행
    warned = launcher._log_text("12:01:03  작업    경고  임베딩 요청 다시 보냄")
    step = launcher._log_text("◇  내장 DB · PostgreSQL 18.6")

    # 확인: 글은 그대로, 경고에만 색이 붙는다
    assert warned.plain == "12:01:03  작업    경고  임베딩 요청 다시 보냄"
    assert any("yellow" in str(span.style) for span in warned.spans)
    assert step.plain == "◇  내장 DB · PostgreSQL 18.6"


def test_already_running_without_terminal_only_tells_and_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 백그라운드에서 한 번 더 실행했다
    opened: list[str] = []
    monkeypatch.setattr(supervisor, "open_browser", opened.append)
    term, buffer = _terminal()
    args = launcher.argparse.Namespace(yes=False, no_browser=False)

    # 실행
    start_again = launcher._already_running(
        _settings(tmp_path), term, "http://127.0.0.1:8100", args
    )

    # 확인
    assert start_again is False
    assert opened == ["http://127.0.0.1:8100"]
    assert "TADA가 이미 실행 중입니다" in buffer.getvalue()


def _free_port() -> int:
    """아무도 쓰지 않는 포트 (상태를 물어도 답이 없게)."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
