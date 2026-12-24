# /// script
# dependencies = ["httpx==0.28.1"]
# ///
"""uv run scripts/docker_check.py --image tada:local

배포용 compose.yaml만 복사해서 새 프로젝트를 만든다. 기존 .env와 볼륨은 쓰지 않는다.
예제 CSV를 실제 워커로 가져오고 컨테이너를 교체한 뒤 데이터와 설정을 다시 읽는다.
"""

import argparse
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/retrieval/haesol/05-review.csv"


def wait_for(client: httpx.Client, path: str, ready) -> dict:
    deadline = time.monotonic() + 120
    while True:
        body = client.get(path).raise_for_status().json()
        if ready(body):
            return body
        if time.monotonic() > deadline or body.get("status") in ("failed", "canceled"):
            raise RuntimeError(f"{path} 준비 실패 {body}")
        time.sleep(1)


def check_web(client: httpx.Client) -> None:
    for path in ("/", "/demo/", "/studio/"):
        body = client.get(path).raise_for_status().text
        assert 'type="module"' in body and "assets/" in body, path
    assert client.get("/healthz").json()["app"] == "dent"
    assert client.get("/readyz").raise_for_status().json()["ready"]
    for headers in ({"Host": "invalid.example"}, {"Origin": "http://invalid.example"}):
        assert client.get("/api/v1/datasets", headers=headers).status_code == 403
    # 인증 페이지로 이동하지 않고 로컬 콜백 주소와 사용자의 로그인 취소 경로만 확인한다.
    login = client.post("/api/v1/chatgpt/login", json={}).raise_for_status()
    query = parse_qs(urlparse(login.json()["url"]).query)
    assert query["redirect_uri"] == [str(client.base_url.join("/auth/callback"))]
    denied = client.get(
        "/auth/callback",
        params={"state": query["state"][0], "error": "access_denied"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert denied.status_code == 303 and "chatgpt=denied" in denied.headers["location"]


def import_example(client: httpx.Client) -> int:
    preview = client.post("/api/v1/uploads", files={"file": (EXAMPLE.name, EXAMPLE.read_bytes())})
    response = client.post(
        "/api/v1/retrieval/imports",
        json={
            "new_dataset_name": "해솔시 검색 검증",
            "source": "file",
            "upload_id": preview.raise_for_status().json()["upload_id"],
            "mapping": {
                "shape": "scored",
                "query": "query",
                "document": "document",
                "score": "score",
                "group_column": "origin",
                "split": "split",
            },
        },
    )
    path = f"/api/v1/imports/{response.raise_for_status().json()['id']}"
    finished = wait_for(client, path, lambda row: row["status"] == "done")
    return finished["dataset_id"]


def check_dataset(client: httpx.Client, dataset: int) -> None:
    overview = (
        client.get(f"/api/v1/retrieval/datasets/{dataset}/overview").raise_for_status().json()
    )
    checks = {item["key"]: item for item in overview["checks"]}
    assert checks["conflict"]["view_count"] == 1
    print("검색 질의", overview["query_count"], "판정 충돌 1건 확인")


def run(image: str, folder: Path) -> None:
    project = "tada-test-" + secrets.token_hex(6)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    shutil.copyfile(ROOT / "compose.yaml", folder / "compose.yaml")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TADA_", "COMPOSE_"))}
    env.update(TADA_IMAGE=image, TADA_PORT=str(port))

    def compose(*args: str) -> None:
        subprocess.run(
            ["docker", "compose", "-p", project, "-f", "compose.yaml", *args],
            cwd=folder,
            env=env,
            check=True,
        )

    up = ("up", "-d", "--pull", "never", "--wait", "--wait-timeout", "240")
    workers = "/api/v1/workers"
    try:
        compose(*up)
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=45, trust_env=False
        ) as client:
            check_web(client)
            wait_for(client, workers, lambda row: row["running"] == row["count"] == 4)
            dataset = import_example(client)
            check_dataset(client, dataset)
            client.put(workers, json={"count": 2}).raise_for_status()
            wait_for(client, workers, lambda row: row["running"] == row["count"] == 2)
            compose(*up, "--force-recreate")
            wait_for(client, workers, lambda row: row["running"] == row["count"] == 2)
            check_dataset(client, dataset)
        print("설치, 워커, 로그인 취소, 검색 진단, 재생성 후 복구 통과")
    except Exception:
        compose("logs", "--tail", "60")
        raise
    finally:
        compose("down", "--volumes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="격리된 임시 프로젝트에서 배포 이미지 검증")
    parser.add_argument("--image", default="tada:local")
    with tempfile.TemporaryDirectory() as tmp:
        run(parser.parse_args().image, Path(tmp))
