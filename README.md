<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/banner-dark.svg">
  <img src="docs/brand/banner-light.svg" width="100%" alt="TADA · Train AI with Data Agents">
</picture>

[![CI](https://github.com/sophus1004/tada/actions/workflows/ci.yml/badge.svg)](https://github.com/sophus1004/tada/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

TADA(타다)는 분류와 검색에 쓸 데이터를 정리하고, 그 데이터로 모델을 학습해 성능을 비교하는 도구입니다. 내 컴퓨터에서 실행하고 브라우저로 씁니다.

저장소에 있는 [`05-review.csv`](examples/retrieval/haesol/05-review.csv)의 50행과 51행에는 같은 질문이 나옵니다.

> 도서관에서 빌린 책을 더 오래 보려면 어떻게 해야 하나요?

두 행에 연결된 대출 연장 안내문도 같습니다. 다른 건 점수 하나입니다. 50행에서는 정답(3점), 51행에서는 오답(0점)입니다.

예제에서는 두 줄이 나란히 있어 금방 눈에 띕니다. 여러 파일을 합치다 보면 이런 오류를 찾기가 꽤 어렵습니다. TADA는 서로 어긋나는 판정을 모아 보여 줍니다. 원문을 보면서 직접 고치거나, 반복되는 정리 작업은 에이전트에 맡길 수 있습니다.

[설치와 실행](#설치와-실행) · [예제 데이터](examples/retrieval/haesol) · [기능별 문서](docs/features.md) · [개발자용 안내](#개발자용-안내) · [변경 기록](CHANGELOG.md)

## 초보자용 안내

### 설치와 실행

[Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), [Node.js 24](https://nodejs.org/), [pnpm](https://pnpm.io/)이 필요합니다. [지원하는 운영체제](docs/setup.md#지원-환경)

```bash
git clone https://github.com/sophus1004/tada.git
cd tada
uv sync --locked
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
uv run tada
```

처음 실행하면 내장 데이터베이스를 준비한 뒤 브라우저에서 [작업 공간](http://127.0.0.1:8000/)을 엽니다. 다음부터는 `tada` 폴더에서 `uv run tada`만 실행하면 됩니다. 터미널을 닫아도 서버는 계속 실행됩니다. 종료 명령은 `uv run tada stop`입니다.

[데모](http://127.0.0.1:8000/demo/)에서는 브라우저 안에서만 작업합니다. 실제로 모델을 학습하거나 외부 AI를 호출하지 않습니다. 작업 공간에서는 예제 데이터를 고친 내용도 서버에 저장됩니다.

### 도서관 예제

위의 두 행을 찾아보는 데는 모델도 API 키도 필요 없습니다.

1. 작업 공간에서 **새 작업 → 검색**을 열고 `examples/retrieval/haesol/05-review.csv`를 선택합니다.
2. **점수** 형식을 고르고 질의, 문서, 점수 칸에 각각 `query`, `document`, `score`를 연결합니다. 원문 칸은 `origin`, 분할 칸은 `split`입니다.
3. 가져오기가 끝나면 **진단 → 판정 충돌**을 엽니다. 도서관 질문 한 건이 나옵니다.

안내문을 읽어 보면 반납일 하루 전까지 한 번에 한해 7일을 연장할 수 있고, 다음 예약자가 있으면 연장이 제한된다고 나옵니다. 질문에 답이 되는 문서이므로 정답으로 남깁니다. [다른 오류와 해설](examples/retrieval/haesol/README.md#05-실습-정답표)

### 에이전트에게 맡길 때

사내 규정은 잔뜩 있는데 검색에 쓸 질문이 하나도 없을 때가 있습니다. 이럴 때는 에이전트가 긴 문서를 나누고 질문 초안을 만듭니다. **예시 · 회사 규정과 FAQ**를 열고 **에이전트에게 맡기기**를 누르면 어떤 순서로 작업할지 먼저 볼 수 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/agent-plan-dark.png">
  <img src="docs/images/agent-plan-light.png" alt="회사 규정과 FAQ의 진단 결과 옆에 열린 에이전트 작업 계획">
</picture>

**진단**과 작업 계획은 데이터를 바꾸지 않습니다. **실행 시작**을 누르면 자동 수정 항목은 바로 반영될 수 있고, 자물쇠가 붙은 단계에서는 승인을 기다립니다. 한 건씩 직접 고칠 때는 **수정 및 검토**를 엽니다.

외부 모델을 쓰면 작업에 필요한 자료를 해당 서버로 보냅니다. API 요금이나 구독 사용량이 발생할 수 있습니다. [모델 연결](docs/setup.md#모델-연결) · [ChatGPT 구독과 사용량](docs/setup.md#chatgpt-구독-연결)

<details>
<summary>창을 닫은 뒤 이어서 작업하기</summary>

홈의 **이어서 열기**로 마지막 화면에 돌아갈 수 있습니다. 데이터셋 목록에서 **실행 중**이나 **승인 대기**를 누르면 해당 에이전트가 열립니다. **작업 이력 → 에이전트별 마지막 작업**에는 변경한 건수와 보류한 건수가 표시됩니다. 보고서가 있으면 **보고서 저장**으로 내려받을 수 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/workspace-dark.png">
  <img src="docs/images/workspace-light.png" alt="최근 데이터셋과 작업 기록이 보이는 홈 화면">
</picture>

</details>

### 내 데이터로 작업하기

| 가지고 있는 자료 | 새 작업에서 고를 유형 | 예시 |
|---|---|---|
| 문의와 분류명 | [분류](docs/features.md#분류) | 같은 문의에 서로 다른 라벨이 붙은 경우 찾기 |
| 문서, FAQ, 검색 질문 | [검색](docs/features.md#검색) | 개정 전후의 문서를 비교하고 답의 근거 확인하기 |
| 대화와 답변 후보 | [생성](docs/features.md#생성) | 같은 지시에 대한 두 답변 비교하기 |
| 에이전트 실행 기록 | [평가](docs/features.md#평가) | 사람과 자동 채점기의 판정이 엇갈린 사례 찾기 |

검색 모델을 학습할 때는 평가할 질문을 먼저 빼 둡니다. 학습에 쓰지 않은 질문으로 기존 모델과 새 모델을 비교해야 어느 쪽이 정답 문서를 더 잘 찾는지 알 수 있습니다.

- 문서만 있다면 [원문에서 핵심 사실을 추려 학습 질문 만들기](docs/features.md#핵심-사실에서-학습까지)
- 질문과 정답이 있다면 [데이터 분할부터 모델 비교까지](docs/features.md#분할부터-모델-비교까지)
- 학습 없이 검색만 해 본다면 [원문 검색과 재순위화](docs/features.md#검색-시험과-원문-읽기)

<details>
<summary>예시 문서 150개를 ZIP으로 내보내기</summary>

질문이나 정답이 없어도 문서만 내보낼 수 있습니다. 이 과정에서는 문서를 수정하거나 모델을 학습하지 않습니다.

[데이터셋](http://127.0.0.1:8000/#/datasets)에서 **백과 문서**를 검색해 **예시 · 백과 문서**를 엽니다. 목록에 없으면 **새 작업 → 검색 → 예시 데이터**에서 추가합니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step-find-dark.png">
  <img src="docs/images/step-find-light.png" alt="데이터셋 검색 결과에 표시된 예시 · 백과 문서">
</picture>

진단 화면에서 **내 문서에서 찾아보기 → 색인용 문서 받기**를 선택합니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step-goal-dark.png">
  <img src="docs/images/step-goal-light.png" alt="내 문서에서 찾아보기와 색인용 문서 받기 버튼">
</picture>

**문서 색인**과 문서 수 150을 확인한 뒤 **파일 만들기**를 누릅니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step-file-dark.png">
  <img src="docs/images/step-file-light.png" alt="문서 150개를 내보내는 파일 만들기 화면">
</picture>

**내려받기**를 누르면 `예시 · 백과 문서-corpus.zip`이 저장됩니다. 압축을 풀면 문서와 원문, 처리 규칙이 들어 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step-save-dark.png">
  <img src="docs/images/step-save-light.png" alt="완성된 ZIP 파일과 내려받기 버튼">
</picture>

</details>

## 개발자용 안내

기존 DENT 사용자라면 [업데이트와 이전 방법](docs/setup.md#업데이트)을 먼저 확인하세요.

### 저장소 구조

| 경로 | 내용 |
|---|---|
| [`web/src`](web/src) | Vue 작업 공간과 [스튜디오](web/src/studio) |
| [`web/demo`](web/demo) | IndexedDB에 저장하는 독립 데모 |
| [`src/tada/modules`](src/tada/modules) | 분류, 검색, 생성, 평가 모듈 |
| [`src/tada/system`](src/tada/system) | 작업 대기열, 에이전트 실행, 모델 관리 |
| [`migrations`](migrations) | Alembic 마이그레이션 |

FastAPI가 빌드한 웹 앱과 `/api/v1`을 제공합니다. 가져오기와 학습처럼 오래 걸리는 작업은 워커가 처리합니다. 내장 PostgreSQL 데이터와 업로드한 파일, 학습한 모델은 기본적으로 `storage/`에 저장합니다. [서버 구조도](docs/setup.md#개발)

### 로컬 개발

[설치와 실행](#설치와-실행)으로 백엔드를 띄운 뒤 다른 터미널에서 프론트엔드 개발 서버를 실행합니다. 기본 포트는 5173이고 API 요청은 8000번으로 전달됩니다.

```bash
pnpm --dir web dev
```

[API 문서](http://127.0.0.1:8000/api/docs)에서 요청과 응답 형식을 확인할 수 있습니다.

```bash
# 실행 중이거나 승인을 기다리는 작업
curl http://127.0.0.1:8000/api/v1/helper/latest

# 데이터셋 6번의 에이전트별 마지막 작업
curl 'http://127.0.0.1:8000/api/v1/helper/latest?dataset_id=6'
```

### 테스트

저장소 루트에서 실행합니다. `TEST_DATABASE_URL`을 지정하지 않으면 pytest가 임시 DB를 만듭니다.

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
pnpm --dir web test
pnpm --dir web build
```

[서버 실행과 종료](docs/setup.md#실행과-종료) · [LAN 접속](docs/setup.md#같은-공유기의-다른-pc에서-열기) · [외부 DB와 환경 변수](docs/setup.md#설정) · [개발 원칙](docs/principles.md)

[기술 보고서](docs/reports) · [로드맵](docs/features.md#로드맵) · [브랜드 이미지](docs/brand) · [Apache 2.0](LICENSE)
