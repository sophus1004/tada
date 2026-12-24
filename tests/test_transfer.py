"""내장 DB 이전 시 기존 저장소와 사용자 인증 파일을 보호한다."""

import pytest

from tada import transfer
from tada.system import embedded_db
from tada.system.config import Settings
from tada.system.exceptions import StartupError


def config(root):
    return Settings(_env_file=None, database_url=None, storage_dir=root)


def test_transfer_preserves_rows_files_and_skips_local_state(tmp_path):
    original = config(tmp_path / "native")
    restored = config(tmp_path / "docker")
    folder = tmp_path / "backup"
    server = embedded_db.ensure_running(original)
    uri = server.replace(embedded_db.DRIVER_URL_PREFIX, embedded_db.PACKAGE_URL_PREFIX)
    try:
        embedded_db._run_sql(uri, "CREATE TABLE sample AS SELECT 42 AS id")
        with pytest.raises(StartupError, match="종료"):
            transfer.transfer(original, folder, restore=False)
    finally:
        embedded_db.stop(original)
    for path in (
        "uploads/example.csv",
        "models/trained/file",
        "models/choices.json",
        "chatgpt/token",
    ):
        file = original.storage_path / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(b"sample")
    transfer.transfer(original, folder, restore=False)
    assert not (folder / "chatgpt").exists()
    assert not (folder / "models/choices.json").exists()
    with pytest.raises(StartupError, match="새 백업"):
        transfer.transfer(original, folder, restore=False)
    transfer.transfer(restored, folder, restore=True)
    assert (restored.storage_path / "uploads/example.csv").read_bytes() == b"sample"
    assert (restored.storage_path / "models/trained/file").is_file()
    with pytest.raises(StartupError, match="비어"):
        transfer.transfer(restored, folder, restore=True)
    server = embedded_db.ensure_running(restored)
    try:
        uri = server.replace(embedded_db.DRIVER_URL_PREFIX, embedded_db.PACKAGE_URL_PREFIX)
        assert embedded_db._run_sql(uri, "SELECT id FROM sample").strip() == "42"
    finally:
        embedded_db.stop(restored)


def test_refuse_external_or_overlapping_storage(tmp_path):
    external = Settings(_env_file=None, database_url="postgresql+asyncpg://localhost/dent")
    with pytest.raises(StartupError, match="내장 DB 전용"):
        transfer.transfer(external, tmp_path / "backup", restore=False)
    with pytest.raises(StartupError, match="다른 위치"):
        transfer.transfer(config(tmp_path), tmp_path / "backup", restore=False)


def test_copy_failure_leaves_destination_empty(tmp_path, monkeypatch):
    folder = tmp_path / "backup"
    folder.mkdir()
    (folder / transfer.DUMP).write_bytes(b"bad")
    settings = config(tmp_path / "data")

    def fail(*args, **kwargs):
        raise StartupError("복원 실패")

    monkeypatch.setattr(transfer, "_postgres", fail)
    with pytest.raises(StartupError, match="복원 실패"):
        transfer.transfer(settings, folder, restore=True)
    assert not list(settings.storage_path.iterdir())
