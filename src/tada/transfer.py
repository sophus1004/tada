"""중지된 TADA의 내장 DB와 파일을 네이티브와 Docker 사이에 옮긴다.

python -m tada.transfer backup 폴더
python -m tada.transfer restore 폴더
복원은 직접 만든 백업과 비어 있는 저장소에만 한다.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import embedded_postgres

from tada.system import embedded_db
from tada.system.config import EMBEDDED_DB_DIR_NAME, Settings, get_settings
from tada.system.exceptions import StartupError

DUMP = "tada.dump"
FILES = ("uploads", "snapshots", "exports", "models", "model-evals")
BIN = Path(embedded_postgres.__file__).parent / "pginstall" / "bin"


def _copy_files(source: Path, target: Path) -> None:
    """작업 데이터만 복사한다. 토큰, 로그, 실행 상태와 원래 장치의 모델 로드 설정은 옮기지 않는다."""

    def ignore(folder: str, names: list[str]) -> set[str]:
        if any((Path(folder) / name).is_symlink() for name in names):
            raise StartupError(f"연결된 파일은 직접 옮겨 주세요. {folder}")
        if Path(folder) == source / "models":
            return {"choices.json", "verified.json"}
        return set()

    for name in FILES:
        path = source / name
        if path.is_symlink():
            raise StartupError(f"연결된 폴더는 직접 옮겨 주세요. {path}")
        if path.exists():
            shutil.copytree(path, target / name, ignore=ignore)


def _postgres(pgdata: Path, dump: Path, *, restore: bool) -> None:
    if (pgdata / "postmaster.pid").exists():
        raise StartupError("TADA와 내장 데이터베이스를 먼저 종료하세요.")
    name = "pg_restore" if restore else "pg_dump"
    command = BIN / (name + ".exe" if os.name == "nt" else name)
    try:
        url = embedded_db.ensure_running_at(pgdata).replace(
            embedded_db.DRIVER_URL_PREFIX, embedded_db.PACKAGE_URL_PREFIX, 1
        )
        args = ["--single-transaction", str(dump)] if restore else ["-Fc", "-f", str(dump)]
        subprocess.run([command, "--no-owner", "--no-acl", "--dbname", url, *args], check=True)
    finally:
        if (pgdata / "postmaster.pid").exists() and not embedded_db.stop_at(pgdata):
            raise StartupError("이전용 DB를 종료하지 못했습니다. 로그를 확인하세요.")


def transfer(settings: Settings, folder: Path, *, restore: bool) -> None:
    if not settings.uses_embedded_database:
        raise StartupError("내장 DB 전용입니다. 외부 DB는 별도로 백업하세요.")
    root = settings.storage_path.resolve()
    folder = folder.resolve()
    if folder.is_relative_to(root) or root.is_relative_to(folder):
        raise StartupError("백업 폴더와 저장소를 서로 다른 위치에 두세요.")
    if restore:
        if not (folder / DUMP).is_file():
            raise StartupError("백업 폴더에 tada.dump가 없습니다.")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise StartupError("비어 있는 새 저장소에만 복원할 수 있습니다.")
        # 복사와 DB 복원을 모두 마친 뒤에만 새 저장소에 보인다.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            _copy_files(folder, stage)
            _postgres(stage / EMBEDDED_DB_DIR_NAME, folder / DUMP, restore=True)
            for item in stage.iterdir():
                item.rename(root / item.name)
    else:
        if not (settings.embedded_database_path / "PG_VERSION").is_file():
            raise StartupError("저장소에 내장 데이터베이스가 없습니다.")
        if folder.exists():
            raise StartupError("새 백업 폴더 이름을 지정하세요.")
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp)
            _postgres(settings.embedded_database_path, stage / DUMP, restore=False)
            _copy_files(root, stage)
            stage.rename(folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["backup", "restore"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        transfer(get_settings(), args.folder, restore=args.action == "restore")
    except (StartupError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"작업을 완료하지 못했습니다. {error}\n")
    print(
        "복원 완료 · 모델을 사용할 장치를 다시 선택하세요."
        if args.action == "restore"
        else "백업 완료"
    )


if __name__ == "__main__":
    main()
