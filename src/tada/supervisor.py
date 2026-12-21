"""관리 프로세스: TADA의 프로세스들을 띄우고 지켜보고 종료한다. python -m tada.supervisor (런처가 뒤에 띄운다)

런처(uv run tada)가 로드해 둔 내장 모델을 살핀 뒤 이 프로세스를 터미널과 떨어뜨려 띄운다(창을 닫아도 계속 돈다).
uv run tada --foreground면 런처가 같은 일을 자기 안에서 한다(run 함수, 터미널에 바로 보인다).
- 순서: 내장 DB 실행 · 테이블 올리기 → 모델 서버 → API 서버 → 작업 실행기(정한 수만큼, 번호 1부터) → 준비됨 →
  지켜보기 → 종료. 내장 DB를 여기서 실행하는 까닭: 런처의 터미널 창을 닫아도(Windows는 창에 붙은 프로세스가
  같이 종료된다) DB가 남게.
- 작업 실행기: 실행기 수는 화면에서 바꾸고 DB에 둔다(system.workers). 몇 초마다 API로 읽어 늘리거나(빈 번호를 띄움)
  줄인다(큰 번호부터 종료하라고 알림: 하던 작업을 끝내면 종료, 강제 종료 시간 없음). 실행기 하나가 멈추면 그 번호만
  다시 띄우고(5분에 3번까지, 넘으면 알리고 그 번호는 둔다), 번호마다 상태를 storage/run/workers.json에 적는다.
  API 서버가 멈추면 나머지도 종료한다.
- 내장 모델: 화면이 storage/models/choices.json에 적은 대로 몇 초마다 모델 서버를 띄우고 종료한다(sync_models). 실행할 때는 적힌
  모델을 API 서버보다 먼저 띄운다. 역할마다 서버 하나라, 로드할 모델이 바뀌면 앞 서버가 끝난 뒤 새 서버를 띄운다.
- 기록(storage/run/dent.json): 관리 프로세스 번호 · 만든 시각 · 포트 · 단계(starting · ready · failed) · 단계 줄 · 실패 까닭.
  런처의 실행 화면 · uv run tada status · stop이 읽는다. 깔끔히 종료하면 지우고, 실패하면 까닭과 함께 남긴다.
- 종료: storage/run/stop 파일이 생기면(uv run tada stop) 차례로 종료한다. 신호(SIGINT · SIGTERM · SIGHUP, Windows는 Ctrl+Break)도 같다.
- 출력: 뒤에서 돌 때는 storage/logs/dent.log에 실행 화면과 같은 줄을 적는다(uv run tada logs가 이어 보인다).
  자식 프로세스의 출력은 '시각  이름  내용'으로 바꾸고(실행하는 동안은 경고 · 오류만), 모델 서버의 줄은 그 로그 파일에만 둔다.
  모델의 진행(확인 · 불러오기 · 준비됨 · 실패)은 모델 서버에 물어 한 줄씩 적는다.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import httpx
import psutil
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from dotenv import dotenv_values
from prompt_toolkit.utils import get_cwidth
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.text import Text

from tada.system import devices, embedded_db, embedded_models, serving, workers
from tada.system.checks import ALEMBIC_INI
from tada.system.config import DEFAULT_PORT, LOOPBACK_HOST, PROJECT_ROOT, Settings, get_settings
from tada.system.devices import Device
from tada.system.embedded_models import (
    MODEL_LOG_FILES,
    MODELS_OF_ROLE,
    ROLE_LABELS,
    ModelChoice,
    ServerPhase,
    ServerState,
)
from tada.system.exceptions import StartupError
from tada.system.lan import addresses as lan_addresses
from tada.system.models import ConnectionRole
from tada.system.terminal import (
    ACCENT,
    CHILD_LINE,
    Terminal,
    bytes_text,
    elapsed_text,
    minutes_text,
)
from tada.system.workers import SlotState

# 띄울 프로세스 이름과 모듈. 작업 실행기는 번호마다 하나씩 띄운다('작업 실행기 2').
API = "API"
WORKER = "작업 실행기"
PROCESSES = {API: "tada.server"}
WORKER_MODULE = "tada.worker"

# 이 파일을 모듈로 띄우는 이름 (런처가 뒤에 띄운다)
SUPERVISOR_MODULE = "tada.supervisor"

# 관리 프로세스가 찾아 종료하는 TADA 프로세스의 모듈 (창을 닫아 주인 없이 남은 것을 정리할 때)
TADA_MODULES = ("tada.supervisor", "tada.server", "tada.worker", "tada.model_server")

# 기록 · 종료 요청 · 로그 파일 (storage 안)
RUN_DIR_NAME = "run"
RECORD_NAME = "dent.json"
STOP_NAME = "stop"
LOG_NAME = "dent.log"

# 기록의 단계
STARTING = "starting"
READY = "ready"
FAILED = "failed"

# 준비될 때까지 기다리는 최대 시간(초)과 확인 간격
READY_TIMEOUT_S = 60.0
READY_POLL_INTERVAL_S = 0.5

# 포트 주인을 물어보거나 상태를 물을 때 기다리는 시간(초)
PROBE_TIMEOUT_S = 2.0

# 실행된 뒤 프로세스가 살아 있는지 · 종료 요청이 있는지 보는 간격(초)과 모델 진행을 묻는 간격(초)
WATCH_INTERVAL_S = 0.5
MODEL_POLL_INTERVAL_S = 2.0

# 종료하라고 한 뒤 기다리는 최대 시간(초). API는 정리 시간(10초)보다 길게. 작업 실행기는 하던 작업을 끝내고
# 종료하는데, TADA를 종료할 때는 이만큼만 기다리고 강제로 종료한다(하던 작업은 다음에 실행할 때 이어서 한다).
# 모두에게 한꺼번에 알리고 함께 기다린다.
STOP_TIMEOUT_S = {API: 15.0, WORKER: 40.0}

# 실행기 수를 다시 읽는 간격(초). 화면에서 바꾸면 이만큼 안에 늘리거나 줄인다.
POOL_POLL_INTERVAL_S = 2.0

# 멈춘 작업 실행기를 다시 띄우는 한도: RESTART_WINDOW_S초 안에 MAX_RESTARTS번 멈추면 그 번호는 두고 알린다
# (실행할 때 확인에서 늘 멈추는 실행기를 끝없이 다시 띄우지 않게).
RESTART_WINDOW_S = 300.0
MAX_RESTARTS = 3

# 내장 모델 서버 프로세스의 모듈, 로그 이름(자식의 줄 앞 이름)
MODEL_SERVER_MODULE = "tada.model_server"
MODEL_LOG_LABELS = {
    ConnectionRole.EMBEDDING: "임베딩 모델",
    ConnectionRole.DECISION_MODEL: "판정 모델",
}

# 모델 서버를 종료하라고 한 뒤 기다리는 최대 시간(초). 서버의 정리 시간(5초)보다 길게.
MODEL_STOP_TIMEOUT_S = 10.0

# 로드한 버전(학습한 버전)의 모델 서버: 로그 줄 앞의 이름 머리. 이 이름으로 시작하는 줄은 모델 서버처럼 터미널에 보이지 않는다.
TRAINED_LABEL_PREFIX = "버전 "

# 남은 프로세스를 종료하라고 한 뒤 기다리는 최대 시간(초). 넘으면 강제로 종료한다.
LEFTOVER_STOP_TIMEOUT_S = 15.0

# 멈춘 모델 서버의 마지막 출력을 몇 줄 보일지 (까닭을 찾게)
LAST_LINES = 12

# 파일 확인 진행을 로그로 알리는 간격(%)
VERIFY_REPORT_STEP = 25

# 100% (진행)
PERCENT = 100

# 실행 상황판의 칸 폭 (한글은 두 칸으로 센다)
BOARD_NAME_WIDTH = 8
BOARD_DEVICE_WIDTH = 22
BOARD_SERVER_WIDTH = 30

# 로그 파일에 적을 때의 줄 폭 (터미널이 아니라 줄을 자르지 않게 넉넉히)
LOG_WIDTH = 160

# 같은 프로세스인지 가를 때 만든 시각이 달라도 되는 차이(초). 번호는 다시 쓰일 수 있어 만든 시각도 본다.
CREATE_TIME_TOLERANCE_S = 1.0


@dataclass
class RunRecord:
    """실행 중인 TADA의 기록 (storage/run/dent.json)."""

    # 관리 프로세스 번호
    pid: int

    # 관리 프로세스를 만든 시각 (psutil). 번호가 다른 프로세스에 다시 쓰였는지 가른다.
    created: float

    # 화면 포트
    port: int

    # 실행한 시각 (time.time)
    started_at: float

    # 단계: starting · ready · failed
    state: str = STARTING

    # 단계 줄 (실행 화면이 그대로 보인다). 예: {'내장 DB': 'PostgreSQL 18.6 · 테이블 최신 0016'}
    steps: dict[str, str] = field(default_factory=dict)

    # 실패 까닭. 없으면 ''
    message: str = ""


@dataclass
class ModelServers:
    """띄운 내장 모델 서버: 역할 → 프로세스 · 고른 것 · 보이는 장치 글."""

    # 역할 → 프로세스 (멈추면 빠진다)
    spawned: dict[ConnectionRole, subprocess.Popen[str]] = field(default_factory=dict)

    # 역할 → 서버가 맡은 것 (멈춘 서버의 것도 남는다, 실행 화면이 보인다)
    choices: dict[ConnectionRole, ModelChoice] = field(default_factory=dict)

    # 역할 → 보이는 장치 글. 예: 'GPU 1 · RTX 4090'
    device_texts: dict[ConnectionRole, str] = field(default_factory=dict)

    # 역할 → 마지막으로 알린 진행 (단계, 진행 칸). 같은 것을 되풀이해 알리지 않게.
    reported: dict[ConnectionRole, tuple[ServerPhase | None, int]] = field(default_factory=dict)

    # 역할 → 띄운 시각 (준비까지 걸린 시간을 알리려고)
    started_at: dict[ConnectionRole, float] = field(default_factory=dict)

    # 역할 → 멈춘 서버가 맡았던 것. 같은 것을 다시 띄우지 않는다(같은 까닭으로 또 멈추지 않게, 언로드했다 로드하면 풀린다).
    exited: dict[ConnectionRole, ModelChoice] = field(default_factory=dict)

    # 역할 → 종료하라고 한 프로세스와 강제로 종료할 시각(time.monotonic). 끝나야 그 포트로 새 서버를 띄운다.
    stopping: dict[ConnectionRole, tuple[subprocess.Popen[str], float]] = field(
        default_factory=dict
    )


@dataclass
class TrainedServers:
    """로드한 버전마다 띄운 모델 서버. 원하는 상태는 API(로드한 버전 목록)에서 읽는다."""

    # 로드한 번호 → 프로세스 (멈추거나 언로드하면 빠진다)
    spawned: dict[int, subprocess.Popen[str]] = field(default_factory=dict)

    # 멈춘 로드한 번호. 다시 띄우지 않고(같은 까닭으로 또 멈추지 않게) 화면에 '멈춤'으로 보인다. 언로드하면 빠진다.
    exited: set[int] = field(default_factory=set)

    # 종료하라고 한 프로세스 → 강제로 종료할 시각(time.monotonic)
    stopping: dict[subprocess.Popen[str], float] = field(default_factory=dict)


@dataclass
class WorkerPool:
    """작업 실행기 번호마다 프로세스 · 상태. 관리 프로세스만 늘리고 줄인다."""

    # 정한 실행기 수 (API에서 읽는다)
    count: int = workers.DEFAULT_WORKERS

    # 번호 → 프로세스 (끝나면 빠진다)
    spawned: dict[int, subprocess.Popen[str]] = field(default_factory=dict)

    # 번호 → 관리 프로세스가 보는 상태 (띄우는 중 · 끝나면 종료 · 다시 띄우는 중 · 멈춤 · 실행 중 아님)
    states: dict[int, SlotState] = field(default_factory=dict)

    # 번호 → 최근에 멈춘 시각들 (다시 띄우는 한도를 잰다)
    crashes: dict[int, deque[float]] = field(default_factory=dict)

    # 다른 실행기가 이미 잡고 있던 번호 (띄우자 0으로 끝났다). 이번 실행에서는 다시 띄우지 않는다.
    taken: set[int] = field(default_factory=set)

    # 실행기를 처음 띄웠는지 (API가 준비된 뒤 정한 수를 읽고 띄운다)
    started: bool = False


class ChildOutput:
    """자식 프로세스의 출력을 받아 보인다(터미널 또는 로그 파일). 프로세스마다 읽는 스레드가 하나다.

    - API 서버 · 작업 실행기: 경고 · 오류는 늘, 정보 줄은 실행된 뒤(show_info)에만 보인다.
    - 모델 서버: 보이지 않는다(모델 서버의 로그 파일에 있다). 멈추면 마지막 줄들을 보인다(recent).
    """

    def __init__(self, term: Terminal) -> None:
        self.term = term

        # 실행된 뒤에는 정보 줄도 보인다
        self.show_info = False

        # 이름 → 마지막 출력 몇 줄
        self.recent: dict[str, deque[str]] = {}

    def follow(self, process: subprocess.Popen[str], label: str) -> None:
        """프로세스의 출력을 읽기 시작한다."""
        self.recent[label] = deque(maxlen=LAST_LINES)
        thread = threading.Thread(target=self._read, args=(process, label), daemon=True)
        thread.start()

    def _read(self, process: subprocess.Popen[str], label: str) -> None:
        """출력을 줄마다 읽어 보인다(프로세스가 끝나 출력이 닫힐 때까지)."""
        if process.stdout is None:
            return
        for raw in process.stdout:
            line = raw.rstrip("\r\n")
            if line.strip():
                self.recent[label].append(line)
                self._show(label, line)

    def _show(self, label: str, line: str) -> None:
        """보일 줄이면 '시각  이름  내용'으로 보인다."""
        is_model_server = label in MODEL_LOG_LABELS.values() or label.startswith(
            TRAINED_LABEL_PREFIX
        )
        if is_model_server:
            return
        is_info = CHILD_LINE.match(line) is not None and self.term.child_level(line) is None
        if is_info and not self.show_info:
            return
        self.term.console.print(self.term.child_line(line))


# ---------- 기록 · 종료 요청 ----------


def run_folder(settings: Settings) -> Path:
    """기록 · 종료 요청을 두는 폴더 (storage/run)."""
    return settings.storage_path / RUN_DIR_NAME


def log_path(settings: Settings) -> Path:
    """뒤에서 돌 때의 로그 (storage/logs/dent.log)."""
    return settings.storage_path / "logs" / LOG_NAME


def read_record(settings: Settings) -> RunRecord | None:
    """실행 중인 TADA의 기록. 없거나 모양이 틀리면 None."""
    try:
        data = json.loads((run_folder(settings) / RECORD_NAME).read_text(encoding="utf-8"))
        return RunRecord(**data)
    except (OSError, ValueError, TypeError):
        return None


def write_record(settings: Settings, record: RunRecord) -> None:
    """기록을 적는다(다른 프로세스가 반쯤 쓴 파일을 읽지 않게 옮겨 넣는다)."""
    folder = run_folder(settings)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"{RECORD_NAME}.tmp"
    temporary.write_text(json.dumps(asdict(record), ensure_ascii=False), encoding="utf-8")
    temporary.replace(folder / RECORD_NAME)


def remove_record(settings: Settings) -> None:
    """기록과 종료 요청을 지운다(깔끔히 종료했을 때)."""
    (run_folder(settings) / RECORD_NAME).unlink(missing_ok=True)
    (run_folder(settings) / STOP_NAME).unlink(missing_ok=True)


def is_alive(record: RunRecord) -> bool:
    """기록의 관리 프로세스가 아직 살아 있는지 (번호와 만든 시각이 같아야 같은 프로세스다)."""
    try:
        process = psutil.Process(record.pid)
        return abs(process.create_time() - record.created) < CREATE_TIME_TOLERANCE_S
    except (psutil.Error, OSError):
        return False


def request_stop(settings: Settings) -> None:
    """관리 프로세스에 종료하라고 알린다(종료 요청 파일). 관리 프로세스가 곧 알아채고 차례로 종료한다."""
    folder = run_folder(settings)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STOP_NAME).write_text("stop", encoding="utf-8")


def stop_requested(settings: Settings) -> bool:
    """종료 요청이 있는지."""
    return (run_folder(settings) / STOP_NAME).exists()


def tada_processes(*, port: int) -> list[psutil.Process]:
    """이 프로젝트 폴더에서 이 포트로 도는 TADA 프로세스(관리 · API 서버 · 작업 실행기 · 모델 서버).

    창을 닫아 주인 없이 남은 것을 찾는다. 같은 폴더에서 다른 포트로 실행한 TADA(시험용)는 건드리지 않는다
    (환경 변수 PORT를 읽을 수 있으면 견준다, PORT가 없으면 기본 포트로 본다).
    """
    found: list[psutil.Process] = []
    me = os.getpid()
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            if process.pid == me:
                continue
            cmdline = process.info.get("cmdline") or []
            is_tada = any(
                part == "-m" and index + 1 < len(cmdline) and cmdline[index + 1] in TADA_MODULES
                for index, part in enumerate(cmdline)
            )
            if not is_tada or Path(process.cwd()).resolve() != PROJECT_ROOT:
                continue
            if _process_port(process) not in (None, port):
                continue
            found.append(process)
        except (psutil.Error, OSError):
            continue
    return found


def _process_port(process: psutil.Process) -> int | None:
    """프로세스의 화면 포트(환경 변수 PORT, 없으면 설정의 기본값). 읽을 수 없으면 None."""
    try:
        value = process.environ().get("PORT")
    except (psutil.Error, OSError):
        return None
    if value is None:
        # 환경 변수가 없으면 그 프로세스는 .env의 PORT(없으면 기본값)로 실행됐다.
        value = dotenv_values(PROJECT_ROOT / ".env").get("PORT") or str(DEFAULT_PORT)
    try:
        return int(value)
    except ValueError:
        return None


def stop_leftovers(processes: list[psutil.Process]) -> int:
    """주인 없이 남은 TADA 프로세스를 종료한다(제때 끝나지 않으면 강제로). 종료한 수."""
    for process in processes:
        try:
            process.terminate()
        except psutil.Error:
            continue
    _gone, alive = psutil.wait_procs(processes, timeout=LEFTOVER_STOP_TIMEOUT_S)
    for process in alive:
        try:
            process.kill()
        except psutil.Error:
            continue
    return len(processes)


# ---------- 띄우기 ----------


def spawn(settings: Settings) -> subprocess.Popen[bytes]:
    """관리 프로세스를 터미널과 떨어뜨려 띄운다. 로그는 storage/logs/dent.log(지난 것은 dent.log.1)."""
    path = log_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.replace(path.with_name(f"{LOG_NAME}.1"))
    remove_record(settings)
    options: dict[str, Any] = {}
    if sys.platform == "win32":
        # 창 없는 자기 콘솔을 가진 새 프로세스 묶음: 런처의 창을 닫아도 살고, 자식에게 Ctrl+Break를 보낼 수 있다.
        options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    else:
        options["start_new_session"] = True
    with path.open("a", encoding="utf-8") as log:
        return subprocess.Popen(
            [sys.executable, "-m", SUPERVISOR_MODULE],
            cwd=PROJECT_ROOT,
            env=child_env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            **options,
        )


def child_env() -> dict[str, str]:
    """자식 프로세스의 환경 변수: 출력을 바로바로 UTF-8로 내보내라는 값."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def device_texts(choices: list[ModelChoice], found: list[Device]) -> dict[ConnectionRole, str]:
    """역할마다 보이는 장치 글: 'GPU 1 · RTX 4090', 'Apple GPU · Apple M4'."""
    texts: dict[ConnectionRole, str] = {}
    for choice in choices:
        device = next((item for item in found if item.key == choice.device), None)
        texts[choice.role] = (
            " · ".join(part for part in (device.label, device.name) if part)
            if device
            else choice.device
        )
    return texts


# ---------- 돌리기 ----------


def run(
    settings: Settings,
    choices: list[ModelChoice],
    term: Terminal,
    *,
    found: list[Device],
    finish_detail: str,
    on_ready: Callable[[], None] | None = None,
) -> int:
    """DB → 모델 서버 → API 서버 → 작업 실행기를 띄우고, 종료하라고 할 때까지 지켜본 뒤 차례로 종료한다. 끝난 코드.

    종료: 종료 요청 파일 · 신호(Ctrl+C · 창 닫기 · SIGTERM). API 서버가 멈추면 나머지도 종료하고 1.
    작업 실행기가 멈추면 그 번호만 다시 띄운다.
    """
    record = RunRecord(
        pid=os.getpid(),
        created=psutil.Process().create_time(),
        port=settings.port,
        started_at=time.time(),
    )
    (run_folder(settings) / STOP_NAME).unlink(missing_ok=True)
    write_record(settings, record)
    _listen_for_stop()
    base_url = f"http://{LOOPBACK_HOST}:{settings.port}"
    output = ChildOutput(term)
    processes: dict[str, subprocess.Popen[str]] = {}
    models = ModelServers(device_texts=device_texts(choices, found))
    trained = TrainedServers()
    pool = WorkerPool()
    code = 0
    try:
        _start_database(settings, term, record)
        env = child_env()
        _start_models(models, choices, env=env, output=output)
        for name, module in PROCESSES.items():
            processes[name] = _spawn(module, env=env, output=output, label=name)
        body = _wait_until_ready(
            base_url,
            processes,
            models,
            pool,
            env=env,
            output=output,
            settings=settings,
            term=term,
        )
        if body is None:
            _fail(settings, record, "실행되지 않았습니다 · storage/logs를 확인하세요")
            return 1
        record.state = READY
        write_record(settings, record)
        print_ready(term, base_url, body, models, settings=settings, finish_detail=finish_detail)
        output.show_info = True
        if on_ready is not None:
            on_ready()
        stopped = _watch(
            processes,
            models,
            settings=settings,
            term=term,
            output=output,
            pool=pool,
            env=env,
            base_url=base_url,
            trained=trained,
        )
        if stopped is not None:
            term.fail(f"{stopped}가 멈췄습니다. 위의 안내를 확인하세요. 나머지도 종료합니다.")
            code = 1
    except KeyboardInterrupt:
        term.console.print()
    except StartupError as error:
        term.fail(error.message)
        _fail(settings, record, error.message)
        return 1
    finally:
        term.done("종료하는 중", "API 서버 · 작업 실행기 · 모델 서버 · DB", rail=False)
        _stop(processes, term, pool=pool)
        workers.remove_pool_state(settings)
        forget_unloaded(models, settings=settings)
        _stop_models(models, term)
        stop_trained(trained)
        serving.remove_server_state(settings)
        _stop_embedded_database(settings)
        term.end("TADA를 종료했습니다")
        if record.state != FAILED:
            remove_record(settings)
    return code


def _fail(settings: Settings, record: RunRecord, message: str) -> None:
    """실행하지 못했다고 기록에 남긴다(런처 · status가 까닭을 보인다)."""
    record.state = FAILED
    record.message = message
    write_record(settings, record)


def main() -> int:
    """뒤에서 도는 관리 프로세스: 로드해 둔 내장 모델로 실행하고, 출력은 storage/logs/dent.log에 적는다."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    settings = get_settings()
    path = log_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as log:
        console = Console(
            file=log, color_system=None, width=LOG_WIDTH, soft_wrap=True, highlight=False
        )
        term = Terminal(console)
        choices = list(embedded_models.load_choices(settings).values())
        found = devices.list_devices()
        return run(settings, choices, term, found=found, finish_detail="종료: uv run tada stop")


# ---------- DB ----------


def _start_database(settings: Settings, term: Terminal, record: RunRecord) -> None:
    """내장 DB를 실행하고(떠 있으면 붙고) 테이블을 최신으로 올린다. 외부 DB면 주소만 보인다. 안 되면 StartupError."""
    if not settings.uses_embedded_database:
        _step(settings, term, record, "외부 DB", settings.database_target())
        return
    embedded_db.ensure_running(settings)
    config = Config(str(ALEMBIC_INI))
    config.attributes["configure_logger"] = False
    command.upgrade(config, "head")
    head = ScriptDirectory.from_config(config).get_current_head()
    version = embedded_db.database_version(settings)
    parts = [f"PostgreSQL {version}" if version else "", f"테이블 최신 {head}"]
    _step(settings, term, record, "내장 DB", " · ".join(part for part in parts if part))


def _step(settings: Settings, term: Terminal, record: RunRecord, title: str, detail: str) -> None:
    """단계 줄을 보이고 기록에도 남긴다(뒤에서 돌 때 런처가 기록을 읽어 같은 줄을 보인다)."""
    term.done(title, detail)
    record.steps[title] = detail
    write_record(settings, record)


def _stop_embedded_database(settings: Settings) -> None:
    """내장 DB를 쓰면 종료한다. API 서버 · 작업 실행기 · 모델 서버를 종료한 뒤에 부른다."""
    if settings.uses_embedded_database:
        embedded_db.stop(settings)


# ---------- 프로세스 ----------


def _start_models(
    models: ModelServers,
    choices: list[ModelChoice],
    *,
    env: dict[str, str],
    output: ChildOutput,
) -> None:
    """로드해 둔 모델마다 모델 서버를 띄운다."""
    for choice in choices:
        _spawn_model(models, choice, env=env, output=output, start=_spawn)


def _spawn_model(
    models: ModelServers,
    choice: ModelChoice,
    *,
    env: dict[str, str],
    output: ChildOutput,
    start: Callable[..., subprocess.Popen[str]],
) -> None:
    """모델 서버 하나를 띄운다. 서버는 choices.json에서 자기 역할의 모델을 읽는다."""
    role = choice.role
    models.choices[role] = choice
    models.started_at[role] = time.monotonic()
    models.reported.pop(role, None)
    models.spawned[role] = start(
        MODEL_SERVER_MODULE, role.value, env=env, output=output, label=MODEL_LOG_LABELS[role]
    )


def forget_unloaded(
    models: ModelServers,
    *,
    settings: Settings,
    probe: Callable[[int], ServerState | None] | None = None,
) -> None:
    """종료하기 직전에 로드되어 있지 않은 모델(실패 · 멈춤)을 원하는 상태에서 지운다. 다음 실행에 다시 로드하지 않게.

    로드 중인 모델은 남긴다(사람이 로드하라고 했고 아직 끝나지 않았을 뿐이다). API 서버가 먼저 종료하므로
    그사이 원하는 상태를 고치는 쪽은 없다. 그래도 적힌 것이 서버가 맡은 것과 같을 때만 지운다.
    """
    read = probe or embedded_models.probe_server
    unloaded = dict(models.exited)
    for role in models.spawned:
        server = read(embedded_models.model_port(settings, role))
        if server is not None and server.phase is ServerPhase.FAILED:
            unloaded[role] = models.choices[role]
    saved = embedded_models.load_choices(settings)
    for role, choice in unloaded.items():
        if saved.get(role) == choice:
            embedded_models.save_choice(settings, role, None)


def _stop_models(models: ModelServers, term: Terminal) -> None:
    """모델 서버를 종료한다. 제때 끝나지 않으면 강제로 종료한다. 두 번 불러도 한 번만 종료한다."""
    stopping = {role: process for role, (process, _deadline) in models.stopping.items()}
    processes = {**stopping, **models.spawned}
    for process in processes.values():
        _ask_to_stop(process)
    for role, process in processes.items():
        try:
            process.wait(timeout=MODEL_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            term.warn(f"{ROLE_LABELS[role]} 모델 서버가 제때 끝나지 않아 강제로 종료했습니다")
    models.spawned.clear()
    models.stopping.clear()


def _spawn(
    module: str, *args: str, env: dict[str, str], output: ChildOutput, label: str
) -> subprocess.Popen[str]:
    """프로세스 하나를 띄우고 출력을 따라간다.

    종료는 이 프로세스가 한 번씩 알린다: Mac · Linux는 새 세션, Windows는 새 프로세스 묶음으로 띄운다
    (터미널의 Ctrl+C가 자식에게 바로 가지 않고, 이 프로세스가 차례로 종료하게).
    """
    options: dict[str, Any] = {}
    if sys.platform == "win32":
        options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        options["start_new_session"] = True
    process = subprocess.Popen(
        [sys.executable, "-m", module, *args],
        cwd=PROJECT_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **options,
    )
    output.follow(process, label)
    return process


def _ask_to_stop(process: subprocess.Popen[str]) -> None:
    """종료하라고 알린다: Mac · Linux는 SIGTERM, Windows는 그 프로세스 묶음에 Ctrl+Break."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
    else:
        process.terminate()


def _listen_for_stop() -> None:
    """종료하라는 신호를 Ctrl+C와 똑같이 다룬다: SIGTERM, 창 닫기(Mac · Linux SIGHUP, Windows Ctrl+Break · 창 닫기)."""
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    for name in ("SIGHUP", "SIGBREAK"):
        signum = getattr(signal, name, None)
        if signum is not None:
            signal.signal(signum, _on_window_closed)


def _raise_keyboard_interrupt(_signum: int, _frame: FrameType | None) -> None:
    """종료하라는 신호를 Ctrl+C와 똑같이 다룬다."""
    raise KeyboardInterrupt


def _on_window_closed(_signum: int, _frame: FrameType | None) -> None:
    """창이 닫혔다: 터미널에 더 쓸 수 없으니 출력을 버리고(쓰다 멈추지 않게) Ctrl+C처럼 차례로 종료한다."""
    discard = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - 끝날 때까지 쓰는 출력
    sys.stdout = discard
    sys.stderr = discard
    raise KeyboardInterrupt


def is_port_in_use(port: int) -> bool:
    """이 PC의 포트를 누가 쓰고 있는지."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(PROBE_TIMEOUT_S)
        return sock.connect_ex((LOOPBACK_HOST, port)) == 0


def open_browser(base_url: str) -> None:
    """브라우저로 연다."""
    webbrowser.open(base_url)


# ---------- 실행 · 지켜보기 ----------


def _wait_until_ready(
    base_url: str,
    processes: dict[str, subprocess.Popen[str]],
    models: ModelServers,
    pool: WorkerPool,
    *,
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    term: Terminal,
) -> dict[str, Any] | None:
    """API가 준비되면 작업 실행기를 정한 수만큼 띄우고, 모두 자리를 잡을 때까지 기다린다.

    터미널이면 기다리는 동안 상황판을 보인다. 실행되지 못하면 None. 종료 요청이 오면 KeyboardInterrupt.
    모델 준비는 기다리지 않는다.
    """
    deadline = time.monotonic() + READY_TIMEOUT_S
    last_body: dict[str, Any] | None = None
    states: dict[ConnectionRole, ServerState | None] = {}
    flags = {"api": False, "worker": False}

    def render() -> RenderableType:
        return startup_board(term, models, states, flags, pool=pool)

    live: AbstractContextManager[Any] = (
        Live(get_renderable=render, console=term.console, transient=True, refresh_per_second=8)
        if term.console.is_terminal
        else nullcontext()
    )
    with httpx.Client(timeout=PROBE_TIMEOUT_S) as client, live:
        while time.monotonic() < deadline:
            if stop_requested(settings):
                raise KeyboardInterrupt
            for name, process in processes.items():
                if process.poll() is not None:
                    term.fail(f"실행되지 않았습니다. {name}가 멈췄습니다. 위의 안내를 확인하세요.")
                    return None
            for slot, process in list(pool.spawned.items()):
                code = process.poll()
                if code is None:
                    continue
                del pool.spawned[slot]
                # 0으로 끝났으면 다른 작업 실행기가 그 번호를 이미 잡고 있다. 그것을 쓴다.
                if code == 0:
                    pool.taken.add(slot)
                    continue
                label = worker_label(slot)
                term.fail(f"실행되지 않았습니다. {label} · 멈췄습니다. 위의 안내를 확인하세요.")
                return None
            for role in models.spawned:
                port = embedded_models.model_port(settings, role)
                states[role] = embedded_models.probe_server(port)
            try:
                response = client.get(f"{base_url}/readyz")
                last_body = response.json()
                flags["api"] = response.status_code == 200
                if flags["api"] and not pool.started:
                    count = fetch_worker_count(client, base_url)
                    sync_pool(pool, count=count, env=env, output=output, settings=settings)
                    pool.started = True
                if pool.started:
                    flags["worker"] = _all_workers_ready(client, base_url, pool)
                if flags["api"] and flags["worker"]:
                    for role, state in states.items():
                        models.reported[role] = report_key(state)
                    # 실행기가 모두 자리를 잡은 뒤의 상태로 다시 읽는다(준비 줄에 보인다).
                    return client.get(f"{base_url}/readyz").json()
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                pass
            time.sleep(READY_POLL_INTERVAL_S)

    # 작업 실행기만 늦으면 그대로 실행한다. 화면에 '종료됨'이나 덜 뜬 수로 보인다.
    if last_body is not None and last_body.get("ready"):
        return last_body
    term.fail(f"{READY_TIMEOUT_S:.0f}초 안에 준비되지 않았습니다.")
    for check in (last_body or {}).get("checks", {}).values():
        if not check.get("ok"):
            term.note(str(check.get("detail")))
    return None


def _all_workers_ready(client: httpx.Client, base_url: str, pool: WorkerPool) -> bool:
    """정한 수의 번호가 모두 자리를 잡았는지(다른 실행기가 잡고 있던 번호는 그것으로 친다)."""
    body = client.get(f"{base_url}/api/v1/workers").json()
    running = {slot["slot"] for slot in body["slots"] if slot["state"] == SlotState.RUNNING}
    return all(slot in running for slot in range(1, pool.count + 1))


def worker_label(slot: int) -> str:
    """작업 실행기 번호의 이름: '작업 실행기 2'."""
    return f"{WORKER} {slot}"


def fetch_worker_count(client: httpx.Client, base_url: str) -> int:
    """화면에서 정한 실행기 수를 API로 읽는다."""
    return int(client.get(f"{base_url}/api/v1/workers").json()["count"])


def sync_pool(
    pool: WorkerPool,
    *,
    count: int,
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    term: Terminal | None = None,
) -> None:
    """실행기를 정한 수에 맞춘다: 모자란 번호는 띄우고, 넘는 번호는 큰 것부터 종료하라고 알린다(하던 작업은 끝낸다).

    너무 자주 멈춘 번호 · 다른 실행기가 잡고 있던 번호는 띄우지 않는다. 번호마다 상태를 파일에 적는다.
    """
    previous = pool.count
    pool.count = count
    for slot in range(1, count + 1):
        is_blocked = slot in pool.taken or pool.states.get(slot) is SlotState.FAILED
        if slot in pool.spawned or is_blocked:
            continue
        pool.spawned[slot] = _spawn_worker(slot, env=env, output=output)
        pool.states[slot] = SlotState.STARTING
    for slot in sorted(pool.spawned, reverse=True):
        is_extra = slot > count and pool.states.get(slot) is not SlotState.DRAINING
        if is_extra:
            _ask_to_stop(pool.spawned[slot])
            pool.states[slot] = SlotState.DRAINING
    if term is not None and count != previous:
        term.event(WORKER, f"수 {previous} → {count}")
    workers.write_pool_state(settings, slots=pool.states)


def reap_workers(
    pool: WorkerPool,
    *,
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    term: Terminal,
) -> None:
    """끝난 작업 실행기를 거둔다. 줄여서 끝난 번호는 둔다. 멈춘 번호는 한도 안에서 다시 띄운다."""
    changed = False
    for slot, process in list(pool.spawned.items()):
        code = process.poll()
        if code is None:
            continue
        del pool.spawned[slot]
        changed = True
        label = worker_label(slot)
        was_draining = pool.states.get(slot) is SlotState.DRAINING
        if was_draining or slot > pool.count:
            pool.states[slot] = SlotState.STOPPED
            term.event(label, "종료 · 하던 작업을 마침")
            continue
        if code == 0:
            # 다른 실행기가 이 번호를 잡고 있다(손으로 띄운 실행기 등). 그것을 쓴다.
            pool.taken.add(slot)
            pool.states[slot] = SlotState.STOPPED
            continue
        now = time.monotonic()
        recent = pool.crashes.setdefault(slot, deque())
        recent.append(now)
        while recent and now - recent[0] > RESTART_WINDOW_S:
            recent.popleft()
        log = f"storage/logs/worker-{slot}.log"
        if len(recent) >= MAX_RESTARTS:
            pool.states[slot] = SlotState.FAILED
            minutes = round(RESTART_WINDOW_S / 60)
            term.event(
                label,
                f"{minutes}분에 {MAX_RESTARTS}번 멈춰 다시 띄우지 않습니다 · {log}",
                level="오류",
            )
            continue
        term.event(label, f"멈췄습니다 · 다시 띄웁니다 · {log}", level="경고")
        pool.spawned[slot] = _spawn_worker(slot, env=env, output=output)
        pool.states[slot] = SlotState.RESTARTING
    if changed:
        workers.write_pool_state(settings, slots=pool.states)


def _spawn_worker(slot: int, *, env: dict[str, str], output: ChildOutput) -> subprocess.Popen[str]:
    """작업 실행기 하나를 번호를 주어 띄운다."""
    return _spawn(
        WORKER_MODULE, "--slot", str(slot), env=env, output=output, label=worker_label(slot)
    )


def startup_board(
    term: Terminal,
    models: ModelServers,
    states: dict[ConnectionRole, ServerState | None],
    flags: dict[str, bool],
    *,
    pool: WorkerPool | None = None,
) -> RenderableType:
    """실행하는 동안의 상황판: 모델마다 진행, API 서버 · 작업 실행기(정한 수)는 도는 기호 → 준비됨."""
    rail = term.symbols["rail"]
    lines = [Text.assemble((term.spinner(), ACCENT), "  실행하는 중")]
    for role in models.choices:
        line = Text.assemble((rail, "dim"), "    ")
        line.append_text(_pad(ROLE_LABELS[role], BOARD_NAME_WIDTH))
        line.append_text(_pad(models.device_texts.get(role, ""), BOARD_DEVICE_WIDTH))
        line.append_text(state_text(term, states.get(role)))
        lines.append(line)
    worker_name = WORKER if pool is None else f"{WORKER} {pool.count}개"
    for key, name in (("api", "API 서버"), ("worker", worker_name)):
        mark = Text("준비됨", style="green") if flags[key] else Text(term.spinner(), style=ACCENT)
        line = Text.assemble((rail, "dim"), "    ")
        line.append_text(_pad(name, BOARD_SERVER_WIDTH))
        line.append_text(mark)
        lines.append(line)
    return Group(*lines)


def state_text(term: Terminal, state: ServerState | None) -> Text:
    """모델 서버 상태 한 조각: 진행 막대 · 불러오는 중 · 준비됨 · 실패."""
    if state is None:
        return Text("실행하는 중", style="dim")
    if state.phase is ServerPhase.VERIFYING:
        fraction = state.done_bytes / state.total_bytes if state.total_bytes else 0
        text = Text("확인 중 ", style=ACCENT)
        text.append_text(term.bar(fraction))
        sizes = f"{bytes_text(state.done_bytes)} / {bytes_text(state.total_bytes)}"
        detail = f" {round(fraction * PERCENT)}% · {sizes}"
        if state.eta_s is not None:
            detail += f" · {minutes_text(state.eta_s)}"
        text.append(detail, style="dim")
        return text
    if state.phase is ServerPhase.LOADING:
        return Text("불러오는 중", style=ACCENT)
    if state.phase is ServerPhase.READY:
        return Text("준비됨", style="green")
    return Text(f"실패 · {state.detail}", style="red")


def print_ready(
    term: Terminal,
    base_url: str,
    body: dict[str, Any],
    models: ModelServers,
    *,
    settings: Settings,
    finish_detail: str,
    after: str = "",
) -> None:
    """실행된 뒤의 줄: API 서버 · 작업 실행기 · 모델 셋의 상태 → 끝 줄(주소 · 종료하는 법) → 덧붙이는 흐린 줄(after)."""
    info = body.get("info", {})
    term.done("API 서버", f"{LOOPBACK_HOST}:{settings.port}", rail=False)
    if settings.lan_network:
        for address in lan_addresses(settings):
            term.done("공유기 접속", f"http://{address}:{settings.port} · 로그인 없음", rail=False)
    worker_detail = str(info.get("worker", {}).get("detail", ""))
    worker_value = worker_detail.removeprefix("실행 중 ").replace("대기 작업", "대기")
    term.done("작업 실행기", worker_value, rail=False)
    waiting = False
    for role in (ConnectionRole.EMBEDDING, ConnectionRole.DECISION_MODEL, ConnectionRole.LLM):
        name = ROLE_LABELS.get(role, "LLM")
        if role in models.choices:
            phase = models.reported.get(role, (None, 0))[0]
            is_ready = phase is ServerPhase.READY
            waiting = waiting or not is_ready
            word = "준비됨" if is_ready else "준비 중"
            term.done(f"{name} · 내장", f"{models.device_texts.get(role, '')} · {word}", rail=False)
            continue
        detail = str(info.get(role.value, {}).get("detail", "미연결"))
        term.done(name, detail, rail=False)
    term.rail()
    term.finish("실행 중", base_url, finish_detail)
    if waiting:
        term.after("모델은 뒤에서 준비합니다 · 진행은 홈의 모델 칸과 uv run tada status")
    if after:
        term.after(after)
    term.console.print()


def _watch(
    processes: dict[str, subprocess.Popen[str]],
    models: ModelServers,
    *,
    settings: Settings,
    term: Terminal,
    output: ChildOutput,
    pool: WorkerPool | None = None,
    env: dict[str, str] | None = None,
    base_url: str | None = None,
    trained: TrainedServers | None = None,
) -> str | None:
    """종료 요청이 오거나 API 서버가 멈출 때까지 지켜본다. 멈춘 것의 이름, 종료 요청이면 None.

    작업 실행기는 몇 초마다 정한 수에 맞춰 늘리거나 줄이고, 멈춘 번호는 다시 띄운다.
    로드한 버전의 모델 서버도 같은 때 원하는 상태(로드한 버전 목록)에 맞춰 띄우거나 종료한다.
    내장 모델의 서버도 같은 때 원하는 상태(choices.json)에 맞춘다. 진행이 바뀌면 한 줄씩 알린다.
    모델 서버가 멈추면 알리기만 하고 계속 지켜본다(모델 없이도 데이터를 보고 고칠 수 있다).
    """
    next_poll = 0.0
    next_pool_poll = 0.0
    with httpx.Client(timeout=PROBE_TIMEOUT_S) as client:
        while True:
            if stop_requested(settings):
                return None
            for name, process in processes.items():
                if process.poll() is not None:
                    return name
            reap_models(models, output=output, term=term)
            if pool is not None and env is not None:
                reap_workers(pool, env=env, output=output, settings=settings, term=term)
                if base_url is not None and time.monotonic() >= next_pool_poll:
                    _follow_worker_count(
                        client, base_url, pool, env=env, output=output, settings=settings, term=term
                    )
                    sync_models(
                        models,
                        wanted=embedded_models.load_choices(settings),
                        env=env,
                        output=output,
                        settings=settings,
                    )
                    if trained is not None:
                        _follow_trained(
                            client,
                            base_url,
                            trained,
                            env=env,
                            output=output,
                            settings=settings,
                            term=term,
                        )
                    next_pool_poll = time.monotonic() + POOL_POLL_INTERVAL_S
            if time.monotonic() >= next_poll:
                report_models(models, settings=settings, term=term)
                next_poll = time.monotonic() + MODEL_POLL_INTERVAL_S
            time.sleep(WATCH_INTERVAL_S)


def reap_models(models: ModelServers, *, output: ChildOutput, term: Terminal) -> None:
    """멈춘 모델 서버를 거둔다: 알리고 마지막 출력을 보인다. 내리거나 바꿀 때까지 다시 띄우지 않는다."""
    for role, process in list(models.spawned.items()):
        if process.poll() is None:
            continue
        log = f"storage/logs/{MODEL_LOG_FILES[role]}"
        term.event(ROLE_LABELS[role], f"모델 서버가 멈췄습니다 · {log}", level="오류")
        for line in output.recent.get(MODEL_LOG_LABELS[role], []):
            term.console.print(Text(f"          {line}", style="dim"))
        del models.spawned[role]
        models.exited[role] = models.choices[role]


def sync_models(
    models: ModelServers,
    *,
    wanted: dict[ConnectionRole, ModelChoice],
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    spawn: Callable[..., subprocess.Popen[str]] | None = None,
) -> None:
    """내장 모델 서버를 원하는 상태에 맞춘다: 언로드했거나 바뀐 서버는 종료하라고 알리고, 끝나면 새 서버를 띄운다.

    역할마다 포트가 하나라 앞 서버가 끝나야 띄운다(제때 끝나지 않으면 강제로). 서버마다 도는지 · 멈췄는지를 상태 파일에 적는다.
    """
    for role in MODELS_OF_ROLE:
        choice = wanted.get(role)
        process = models.spawned.get(role)
        if process is not None and models.choices[role] != choice:
            del models.spawned[role]
            _ask_to_stop(process)
            models.stopping[role] = (process, time.monotonic() + MODEL_STOP_TIMEOUT_S)
        if not _is_port_freed(models, role):
            continue
        if models.exited.get(role) != choice:
            models.exited.pop(role, None)
        is_due = choice is not None and role not in models.spawned and role not in models.exited
        if is_due:
            _spawn_model(models, choice, env=env, output=output, start=spawn or _spawn)
    roles = {role.value: True for role in models.spawned}
    roles |= {role.value: False for role in models.exited}
    serving.write_embedded_state(settings, roles=roles)


def _is_port_freed(models: ModelServers, role: ConnectionRole) -> bool:
    """종료하라고 한 앞 서버가 끝났는지. 시간이 지나면 강제로 종료한다."""
    stopping = models.stopping.get(role)
    if stopping is None:
        return True
    process, deadline = stopping
    if process.poll() is None:
        if time.monotonic() < deadline:
            return False
        process.kill()
        process.wait()
    del models.stopping[role]
    return True


def _follow_worker_count(
    client: httpx.Client,
    base_url: str,
    pool: WorkerPool,
    *,
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    term: Terminal,
) -> None:
    """화면에서 정한 실행기 수를 읽어 맞춘다. 읽지 못하면(API가 잠깐 바쁨) 다음에 다시 본다.

    수가 같아도 맞춘다: 줄이는 중에 다시 늘리면, 줄이던 번호가 하던 작업을 끝내고 종료한 뒤 다시 띄워야 한다.
    """
    try:
        count = fetch_worker_count(client, base_url)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return
    sync_pool(pool, count=count, env=env, output=output, settings=settings, term=term)


def _follow_trained(
    client: httpx.Client,
    base_url: str,
    trained: TrainedServers,
    *,
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    term: Terminal,
) -> None:
    """로드한 버전 목록을 읽어 서버를 맞춘다. 읽지 못하면(API가 잠깐 바쁨) 다음에 다시 본다."""
    try:
        specs = client.get(f"{base_url}/api/v1/models/loaded/servers").json()
        wanted = {int(spec["loaded_id"]): spec for spec in specs}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return
    sync_trained(trained, wanted=wanted, env=env, output=output, settings=settings, term=term)


def sync_trained(
    trained: TrainedServers,
    *,
    wanted: dict[int, dict[str, Any]],
    env: dict[str, str],
    output: ChildOutput,
    settings: Settings,
    term: Terminal | None = None,
    spawn: Callable[..., subprocess.Popen[str]] | None = None,
) -> None:
    """로드한 버전마다 서버를 띄우고, 언로드한 버전의 서버는 종료하라고 알린다(제때 끝나지 않으면 강제로). 멈춘 서버는 다시 띄우지 않는다.

    서버마다 도는지 · 멈췄는지를 상태 파일에 적는다(API가 '멈춤'을 보인다).
    """
    start = spawn or _spawn
    for loaded_id in [key for key in trained.spawned if key not in wanted]:
        process = trained.spawned.pop(loaded_id)
        _ask_to_stop(process)
        trained.stopping[process] = time.monotonic() + MODEL_STOP_TIMEOUT_S
    trained.exited &= set(wanted)
    for process, deadline in list(trained.stopping.items()):
        if process.poll() is not None:
            del trained.stopping[process]
        elif time.monotonic() >= deadline:
            process.kill()
            del trained.stopping[process]
    for loaded_id, spec in wanted.items():
        process = trained.spawned.get(loaded_id)
        label = f"{TRAINED_LABEL_PREFIX}{spec['name']}"
        if process is not None and process.poll() is not None:
            del trained.spawned[loaded_id]
            trained.exited.add(loaded_id)
            if term is not None:
                log = f"storage/logs/{serving.log_name(loaded_id)}"
                term.event(label, f"모델 서버가 멈췄습니다 · {log}", level="오류")
            continue
        if process is None and loaded_id not in trained.exited:
            trained.spawned[loaded_id] = start(
                MODEL_SERVER_MODULE,
                "trained",
                "--loaded-id",
                str(loaded_id),
                "--port",
                str(spec["port"]),
                "--device",
                str(spec["device"]),
                "--folder",
                str(spec["folder"]),
                "--max-len",
                str(spec["max_len"]),
                "--name",
                str(spec["name"]),
                env=env,
                output=output,
                label=label,
            )
    servers = {loaded_id: True for loaded_id in trained.spawned}
    servers |= {loaded_id: False for loaded_id in trained.exited}
    serving.write_server_state(settings, servers=servers)


def stop_trained(trained: TrainedServers) -> None:
    """로드한 버전의 서버를 모두 종료한다. 제때 끝나지 않으면 강제로 종료한다."""
    processes = [*trained.spawned.values(), *trained.stopping]
    for process in processes:
        _ask_to_stop(process)
    for process in processes:
        try:
            process.wait(timeout=MODEL_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    trained.spawned.clear()
    trained.stopping.clear()


def report_models(models: ModelServers, *, settings: Settings, term: Terminal) -> None:
    """준비가 끝나지 않은 모델 서버에 물어, 진행이 바뀌었으면 한 줄씩 알린다."""
    for role in list(models.spawned):
        previous = models.reported.get(role, (None, 0))
        if previous[0] in (ServerPhase.READY, ServerPhase.FAILED):
            continue
        state = embedded_models.probe_server(embedded_models.model_port(settings, role))
        key = report_key(state)
        if state is None or key == previous:
            continue
        models.reported[role] = key
        message, level = _report_line(state, models, role)
        term.event(ROLE_LABELS[role], message, level=level)


def _report_line(
    state: ServerState, models: ModelServers, role: ConnectionRole
) -> tuple[str, str | None]:
    """알릴 한 줄의 (내용, 수준)."""
    device = state.device or models.device_texts.get(role, "")
    if state.phase is ServerPhase.FAILED:
        return state.detail or "실패", "오류"
    if state.phase is ServerPhase.READY:
        started_at = models.started_at.get(role, time.monotonic())
        return f"준비됨 · {device} · {elapsed_text(time.monotonic() - started_at)}", None
    if state.phase is ServerPhase.LOADING:
        return f"불러오는 중 · {device}", None
    percent = state.done_bytes * PERCENT // state.total_bytes if state.total_bytes else 0
    sizes = f"{bytes_text(state.done_bytes)} / {bytes_text(state.total_bytes)}"
    detail = f"파일 확인 중 {percent}% · {sizes}"
    if state.eta_s is not None:
        detail += f" · {minutes_text(state.eta_s)}"
    return detail, None


def report_key(state: ServerState | None) -> tuple[ServerPhase | None, int]:
    """알릴지 가르는 열쇠: (단계, 진행 칸). 파일 확인은 25%마다 칸이 바뀐다."""
    if state is None:
        return (None, 0)
    if state.phase is not ServerPhase.VERIFYING or not state.total_bytes:
        return (state.phase, 0)
    return (state.phase, state.done_bytes * PERCENT // state.total_bytes // VERIFY_REPORT_STEP)


def _stop(
    processes: dict[str, subprocess.Popen[str]], term: Terminal, *, pool: WorkerPool | None = None
) -> None:
    """API 서버 · 작업 실행기 모두에게 종료하라고 한꺼번에 알리고 함께 기다린다. 제때 끝나지 않으면 강제로 종료한다."""
    named: list[tuple[str, subprocess.Popen[str], float]] = [
        (name, process, STOP_TIMEOUT_S[name]) for name, process in processes.items()
    ]
    if pool is not None:
        named += [
            (worker_label(slot), process, STOP_TIMEOUT_S[WORKER])
            for slot, process in sorted(pool.spawned.items())
        ]
    for _name, process, _timeout in named:
        _ask_to_stop(process)
    started = time.monotonic()
    for name, process, timeout in named:
        remaining = max(0.0, timeout - (time.monotonic() - started))
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            term.warn(
                f"{name} · 제때 끝나지 않아 강제로 종료했습니다. 하던 작업은 다음에 실행할 때 이어서 합니다"
            )
    if pool is not None:
        pool.spawned.clear()


def short_path(path: Path) -> str:
    """경로를 짧게: 프로젝트 안이면 './…', 집 폴더 안이면 '~/…'."""
    for base, prefix in ((PROJECT_ROOT, "."), (Path.home(), "~")):
        try:
            return f"{prefix}/{path.resolve().relative_to(base)}"
        except ValueError:
            continue
    return str(path)


def _pad(text: str, width: int) -> Text:
    """한글 폭(두 칸)을 세어 width 칸까지 공백을 채운 글."""
    return Text(text + " " * max(1, width - get_cwidth(text)))


if __name__ == "__main__":
    sys.exit(main())
