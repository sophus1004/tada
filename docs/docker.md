# Docker로 TADA 실행하기

[처음 설치](../README.md#설치와-실행) · [기존 작업 가져오기](#기존-데이터-옮기기) · [NVIDIA](#nvidia-gpu) · [공유기 접속](#같은-공유기의-다른-pc에서-열기) · [업데이트](#업데이트) · [직접 빌드](#개발과-배포)

## 처음 실행할 때

Docker Desktop 또는 Docker Engine과 Compose 플러그인이 필요합니다. Linux 컨테이너를 사용합니다. 기존 네이티브 작업을 가져오려면 **처음 켜기 전에** [이전 절차](#기존-데이터-옮기기)를 따르세요.

| 받은 파일 | `docker compose up -d --wait`을 실행하면 |
|---|---|
| [compose.yaml](../compose.yaml) 하나 | 공개된 `ghcr.io/sophus1004/tada:latest` 이미지를 받습니다. CPU용이며 ARM64와 x86-64를 지원합니다. |
| 전체 소스 ZIP 또는 Git 저장소 | [compose.override.yaml](../compose.override.yaml)이 함께 적용되어 현재 소스로 `tada:local` 이미지를 만듭니다. 직접 빌드할 때 사용합니다. |

`compose.yaml`이 있는 폴더에서 실행합니다. 기본 프로젝트 이름은 `tada`입니다. 폴더를 바꿔도 같은 Docker 엔진과 프로젝트 이름을 쓰면 같은 데이터를 엽니다.

```bash
docker compose up -d --wait
docker compose ps
```

브라우저에서 [작업 공간](http://127.0.0.1:8000/)을 엽니다. **설정 → 상태**에서 DB와 워커를 확인하세요. AI 연결 없이도 [도서관 예제](../README.md#도서관-예제)를 가져와 진단할 수 있습니다. 임베딩·판정 모델은 **설정 → 시스템 모델**에서 필요한 것만 받고 로드합니다. [학습용 베이스 모델](setup.md#내장-모델)은 데이터셋의 학습 화면에서 받습니다.

| 자주 하는 일 | 명령 |
|---|---|
| 멈추기 | `docker compose stop` |
| 다시 켜기 | `docker compose start` |
| 실행 로그 보기 | `docker compose logs -f --tail 80` |
| 컨테이너 내리기 | `docker compose down` |

업로드, 내장 PostgreSQL과 pgvector, 설정, 작업 이력, 모델, ChatGPT 인증 파일은 컨테이너의 `/data`에 연결된 `tada_data` 볼륨에 보관합니다. [볼륨](https://docs.docker.com/engine/storage/volumes/)은 컨테이너를 교체해도 유지됩니다. **`docker compose down -v`는 볼륨과 그 안의 자료까지 삭제합니다.** 데모와 브라우저 즐겨찾기는 서버 백업에 포함되지 않습니다.

### 포트와 모델 연결

8000번을 쓰고 있으면 `compose.yaml` 옆의 `.env`에 `TADA_PORT=8100`을 적고 `docker compose up -d --wait`을 다시 실행합니다. 새 주소는 [http://127.0.0.1:8100/](http://127.0.0.1:8100/)입니다. 외부 포트와 내부 포트를 같게 유지해야 ChatGPT 로그인 후 올바른 주소로 돌아옵니다.

- [ChatGPT 로그인](setup.md#chatgpt-구독-연결)은 서버 PC의 **127.0.0.1** 주소에서 합니다. 모델이나 사용량 설정은 네이티브와 같습니다.
- Docker에서 `127.0.0.1`은 컨테이너 자신입니다. 같은 PC에서 따로 띄운 모델 서버는 [Docker Desktop의 호스트 주소](https://docs.docker.com/desktop/features/networking/networking-how-tos/)로 연결합니다. 예를 들어 `http://host.docker.internal:11434/v1`을 입력한 뒤 **연결 확인**을 누릅니다. Linux Engine에서는 호스트의 접근 가능한 주소나 같은 Docker 네트워크의 서비스 이름을 사용하세요.
- 기본 이미지는 CPU를 사용합니다. Mac에서 [PyTorch의 Apple GPU 가속](https://developer.apple.com/metal/pytorch/)을 쓰거나 Linux에서 AMD GPU를 쓰려면 [네이티브 설치](../README.md#네이티브-설치)를 선택하세요.

### NVIDIA GPU

Linux x86-64용 CUDA 13.0 이미지입니다. 호환되는 NVIDIA 드라이버와 [Docker GPU 설정](https://docs.docker.com/compose/how-tos/gpu-support/)이 필요합니다. [compose.cuda.yaml](https://github.com/sophus1004/tada/releases/latest/download/compose.cuda.yaml)을 같은 폴더에 두고 실행합니다.

```bash
docker compose -f compose.yaml -f compose.cuda.yaml up -d --wait
docker compose exec tada python -c "import torch; print(torch.cuda.is_available())"
```

`True`가 나오면 모델의 **로드할 곳**에서 GPU를 선택하세요. 직접 빌드할 때는 저장소 루트에서 `docker build --build-arg TORCH_BACKEND=cu130 -t tada:local-cuda .`를 실행하고 `.env`에 `TADA_CUDA_IMAGE=tada:local-cuda`를 추가한 뒤 위 명령을 사용합니다.

### 같은 공유기의 다른 PC에서 열기

기본값은 [호스트의 127.0.0.1에만 포트를 게시](https://docs.docker.com/engine/network/port-publishing/)합니다. TADA에는 별도 사용자 로그인이 없으며 공유한 기기에서 자료 변경과 유료 모델 사용이 가능합니다. HTTP로 통신하므로 신뢰하는 기기만 있는 망에서만 사용하세요. Docker는 원래 접속자의 주소를 바꿀 수 있습니다. 허용할 기기나 대역은 호스트 방화벽에서 제한하고 인터넷에는 공개하지 마세요.

1. [compose.lan.yaml](https://github.com/sophus1004/tada/releases/latest/download/compose.lan.yaml)을 같은 폴더에 둡니다.
2. 그 폴더의 `.env`에 서버 PC의 실제 사설 IPv4 주소를 적습니다. 예를 들어 `TADA_LAN_IP=192.168.50.49`입니다.
3. 아래 명령으로 실행한 뒤 다른 PC에서 `http://192.168.50.49:8000/`을 엽니다. 접속하는 쪽에는 Docker가 필요 없습니다.

```bash
docker compose -f compose.yaml -f compose.lan.yaml up -d --wait
```

직접 빌드한 CPU 이미지로 공유할 때는 `-f compose.yaml` 뒤에 `-f compose.override.yaml`을 추가합니다. GPU 버전은 같은 자리에 `-f compose.cuda.yaml`을 넣습니다. 공유를 끄려면 `-f compose.lan.yaml`만 빼고 다시 실행합니다. LAN은 컨테이너 안에서 별도 포트 18000으로 받으므로 공유할 때는 `TADA_PORT`로 17998~18000을 피하세요. [네이티브의 LAN_NETWORK](setup.md#같은-공유기의-다른-pc에서-열기)는 Docker에 전달되지 않습니다.

## 기존 데이터 옮기기

내장 DB를 쓰는 경우의 절차입니다. 운영체제가 달라도 옮길 수 있도록 PostgreSQL의 논리 백업과 업로드, 내보내기, 스냅숏, 모델 파일을 함께 복사합니다. 원래 서버가 꺼져 있고 복원할 저장소가 비어 있어야 합니다. 그 외에는 원본을 덮어쓰지 않고 중단합니다.

**백업은 비공개로 보관하세요.** DB에 저장한 모델 API 키도 포함됩니다. ChatGPT 토큰, 로그와 이전 장치의 모델 로드 설정은 제외합니다. [PostgreSQL 복원 시 SQL이 실행](https://www.postgresql.org/docs/current/app-pgrestore.html)되므로 직접 만든 백업만 사용하세요. 모델까지 담을 디스크 여유 공간이 필요합니다.

### 네이티브에서 Docker로

다음 예시는 macOS와 Linux의 터미널 기준입니다. 현재 버전의 저장소 루트에서 실행합니다. 이전 DENT 설치는 [네이티브 업데이트](setup.md#업데이트)부터 진행하세요.

```bash
uv run tada stop
uv run python -m tada.transfer backup ../tada-backup
docker compose run --rm --no-deps -v "$PWD/../tada-backup:/backup:ro" tada python -m tada.transfer restore /backup
docker compose up -d --wait
```

이미 Docker에서 작업을 시작했다면 기존 볼륨을 보존하고 `.env`에 `COMPOSE_PROJECT_NAME=tada-import`를 지정해 새 볼륨에 복원할 수 있습니다. 두 서버를 동시에 켜려면 포트도 바꾸세요. 복원 후 작업 목록과 모델 파일을 확인하고, 필요한 모델을 다시 로드한 뒤 ChatGPT는 다시 로그인합니다. 원래 `storage/`는 그대로 남습니다.

### Docker 백업과 복원

백업을 저장할 폴더를 제외하고 아래 명령은 `compose.yaml`이 있는 폴더에서 실행합니다. GPU와 LAN 옵션을 사용했다면 처음 실행할 때 지정한 `-f` 옵션들을 같은 순서로 붙이세요.

```bash
docker compose stop
mkdir -p ../tada-backups
docker compose run --rm --no-deps -v "$PWD/../tada-backups:/out" tada python -m tada.transfer backup /out/first
docker compose start
```

Linux에서는 컨테이너 사용자(UID 10001)가 백업 경로에 쓸 수 있어야 합니다. 추가 백업은 `first` 대신 새 이름을 사용하세요. 복원할 때는 위의 복원 명령에서 `../tada-backup`을 `../tada-backups/first`로 바꿉니다. 네이티브로 돌아가려면 빈 저장소를 지정해 `STORAGE_DIR=./storage-restored uv run python -m tada.transfer restore ../tada-backups/first`를 실행하고 같은 `STORAGE_DIR`로 기동하세요.

## 업데이트

먼저 작업을 마치고 백업합니다. 배포 이미지를 받는 설치는 아래처럼 업데이트합니다. 특정 버전을 유지하려면 `.env`의 `TADA_IMAGE`에 실제 게시된 전체 이미지 주소와 버전 태그를 지정합니다. GPU판의 변수는 `TADA_CUDA_IMAGE`입니다. GPU와 LAN을 쓰는 경우에는 실행에 사용한 `-f` 옵션을 유지합니다.

```bash
docker compose pull
docker compose up -d --wait
```

소스에서 설치한 경우 최신 소스를 받은 뒤 `docker compose up -d --build --wait`을 실행합니다. 내장 DB는 시작할 때 스키마를 갱신합니다.

### 외부 DB와 추가 설정

네이티브 설정을 실수로 물려받지 않도록 Compose에서는 `.env`의 `TADA_`로 시작하는 값만 앱 설정에 매핑합니다. `TADA_HF_TOKEN`은 비공개 데이터셋, `TADA_LOG_LEVEL`은 로그 수준에 사용합니다. 설정 파일은 커밋하지 마세요.

[외부 PostgreSQL](setup.md#설정)을 사용한다면 Docker에서 접근 가능한 주소를 `TADA_DATABASE_URL`에 지정하고, 첫 기동과 업데이트 전에 `docker compose run --rm --no-deps tada alembic upgrade head`를 실행합니다. 외부 DB와 파일 볼륨은 각각 백업하세요. 네이티브와 Docker를 같은 DB에 동시에 연결하지 마세요.

## 개발과 배포

[Dockerfile](../Dockerfile)은 Node 24로 웹 화면, 스튜디오와 데모를 빌드하고 Python 3.12 환경에 백엔드와 모델 패키지를 설치합니다. 모델 가중치와 로컬 `storage/`는 이미지에 넣지 않습니다. 저장소에서도 `docker compose -f compose.yaml up -d --wait`으로 배포 이미지를 지정할 수 있습니다. [Compose 파일 적용 순서](https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/)

```bash
docker build -t tada:local .
uv run scripts/docker_check.py --image tada:local
```

검증 스크립트가 임시 포트와 전용 볼륨을 만들고 웹 화면, 로그인 취소, 워커 수 변경, CSV 가져오기와 판정 충돌을 확인합니다. 컨테이너를 교체하고 같은 데이터와 설정을 다시 확인한 뒤 테스트 프로젝트만 정리합니다.

[Docker 워크플로](../.github/workflows/docker.yml)는 수동 실행으로 빌드와 설치만 검사합니다. 정식 GitHub 릴리스 태그가 `pyproject.toml`의 버전에 `v`를 붙인 값과 일치하면 검증한 이미지를 GHCR에 게시합니다. CPU는 `latest`와 버전 태그, NVIDIA는 `cuda`와 버전 뒤에 `-cuda`를 붙인 태그를 사용합니다. 릴리스에 `compose.yaml`, `compose.cuda.yaml`, `compose.lan.yaml`을 첨부합니다. 첫 게시 후 [GitHub 패키지 공개 범위](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)를 확인하고 로그인하지 않은 환경에서 내려받을 수 있는지 확인하세요.
