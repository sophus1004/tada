"""실행과 종료 확인: uv run python scripts/launch_check.py [--model]

`tada --no-browser -y`로 뒤에서 실행하고(명령은 실행된 뒤 끝나야 한다) /readyz가 준비되는지, `tada status`가 '실행 중'을 보이는지,
`tada stop`으로 관리 프로세스 · API 서버 · 작업 실행기 · 모델 서버 · 내장 DB가 모두 종료되는지 본다.
Windows · macOS · Linux에서 같은 명령으로 잰다. 여러 OS를 확인하는 CI가 쓴다. 되면 0, 안 되면 1로 끝나고 로그를 보인다.

--model: 내장 임베딩(bge-m3)을 CPU에 올려 본다. 화면의 [받기]와 같은 함수로 모델 패키지와 파일(처음이면 약 2.1GB)을 받고,
storage/models/choices.json에 CPU로 적은 뒤 실행해서, 모델이 준비되면 임베딩 하나를 받아 본다.
"""

import argparse
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tada import supervisor
from tada.system import embedded_models
from tada.system.config import LOOPBACK_HOST, PROJECT_ROOT, Settings
from tada.system.embedded_models import ModelChoice
from tada.system.models import ConnectionRole

# 시험에 쓰는 화면 포트 (개발 중인 TADA와 부딪치지 않게 8000이 아닌 곳)
PORT = 8765

# 준비 · 모델 준비 · 종료를 기다리는 최대 시간(초). 모델은 처음이면 파일을 받느라 오래 걸린다.
READY_TIMEOUT_S = 180
MODEL_TIMEOUT_S = 1800
STOP_TIMEOUT_S = 120

# 상태를 묻는 간격(초)
POLL_INTERVAL_S = 2.0

IS_WINDOWS = sys.platform == "win32"


def main() -> int:
    # 이 스크립트의 출력(한국어 · '→')을 UTF-8로 쓴다. Windows CI 콘솔은 cp1252라 '→'에서 멈췄다(로그는 UTF-8로 읽힌다).
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="TADA 실행과 종료 확인")
    parser.add_argument("--model", action="store_true", help="내장 임베딩을 CPU에 올려 본다")
    args = parser.parse_args()

    settings = Settings(port=PORT)
    if args.model:
        _download_embedding(settings)

    started = _tada("--no-browser", "-y", timeout=READY_TIMEOUT_S)
    ok = started.returncode == 0 and _check(settings, model=args.model)
    status = _tada("status")
    ok = ok and "실행 중" in status.stdout
    legacy = _tada("status", command="dent")
    ok = ok and legacy.returncode == 0 and "실행 중" in legacy.stdout
    stopped = _tada("stop", timeout=STOP_TIMEOUT_S)
    after = _tada("status")
    busy = [port for port in (PORT, PORT + 1, PORT + 2) if _is_port_in_use(port)]
    log = supervisor.log_path(settings)
    if log.exists():
        print("----- storage/logs/dent.log")
        print(log.read_text(encoding="utf-8", errors="replace"))
    print(f"stop 끝난 코드: {stopped.returncode} · 남은 포트: {busy or '없음'}")
    ok = ok and stopped.returncode == 0 and not busy and "실행 중이 아닙니다" in after.stdout
    print("결과:", "통과" if ok else "실패")
    return 0 if ok else 1


def _tada(
    *args: str, command: str = "tada", timeout: float = 60
) -> subprocess.CompletedProcess[str]:
    """tada 명령 하나를 돌리고 출력을 보인다."""
    launcher = Path(sys.executable).parent / (f"{command}.exe" if IS_WINDOWS else command)
    env = dict(os.environ, PORT=str(PORT), PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [str(launcher), *args],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    print(f"$ {command} {' '.join(args)}  → {result.returncode}")
    print(result.stdout + result.stderr)
    return result


def _check(settings: Settings, *, model: bool) -> bool:
    """준비되는지(모델을 올리면 모델 준비와 임베딩 하나까지) 본다."""
    body = _wait_ready()
    if body is None:
        print("준비되지 않았습니다")
        return False
    print("준비됨 · 작업 실행기:", body["info"]["worker"]["detail"])
    pool = _get_json(f"http://{LOOPBACK_HOST}:{PORT}/api/v1/workers")
    running = [slot["slot"] for slot in (pool or {}).get("slots", []) if slot["state"] == "running"]
    print("작업 실행기 번호:", running, "/ 정한 수", (pool or {}).get("count"))
    if not pool or running != list(range(1, int(pool["count"]) + 1)):
        print("작업 실행기가 정한 수만큼 뜨지 않았습니다")
        return False
    print(
        "모델 줄:", [(item["role"], item["state"], item.get("device")) for item in body["models"]]
    )
    if not model:
        return True
    port = embedded_models.model_port(settings, ConnectionRole.EMBEDDING)
    health = _wait_model(port)
    print("임베딩 모델:", health)
    if not health or health.get("status") != "ok":
        return False
    vector = _embed(port, "배송은 언제 오나요?")
    print("임베딩 차원:", len(vector))
    return len(vector) == 1024


def _wait_ready() -> dict | None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        body = _get_json(f"http://{LOOPBACK_HOST}:{PORT}/readyz")
        if body and body.get("ready") and body["info"]["worker"]["ok"]:
            return body
        time.sleep(POLL_INTERVAL_S)
    return None


def _wait_model(port: int) -> dict | None:
    deadline = time.monotonic() + MODEL_TIMEOUT_S
    health = None
    while time.monotonic() < deadline:
        health = _get_json(f"http://{LOOPBACK_HOST}:{port}/health")
        if health and health.get("status") in ("ok", "failed"):
            return health
        time.sleep(POLL_INTERVAL_S)
    return health


def _embed(port: int, text: str) -> list[float]:
    request = urllib.request.Request(
        f"http://{LOOPBACK_HOST}:{port}/v1/embeddings",
        data=json.dumps({"model": "BAAI/bge-m3", "input": [text]}).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["data"][0]["embedding"]


def _download_embedding(settings: Settings) -> None:
    """화면의 [받기]와 같은 함수로 임베딩 모델의 패키지와 파일을 받고, CPU에 올려 두기로 적는다."""
    model = embedded_models.CATALOG["bge-m3"]
    if embedded_models.missing_packages([model]):
        embedded_models.install_packages(should_stop=lambda: False)
    folder = settings.embedded_models_path / model.key
    if embedded_models.files_ready(settings, folder, model) is None:
        embedded_models.download_files(settings, folder, model, on_progress=lambda _done: None)
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cpu")
    embedded_models.save_choice(settings, ConnectionRole.EMBEDDING, choice)


def _get_json(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return json.load(response)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((LOOPBACK_HOST, port)) == 0


if __name__ == "__main__":
    sys.exit(main())
