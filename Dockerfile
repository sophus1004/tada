FROM --platform=$BUILDPLATFORM node:24-bookworm-slim AS web
WORKDIR /build/web
RUN npm install -g pnpm@9.12.0
COPY web/package.json web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY web/ ./
COPY src/tada/modules/ /build/src/tada/modules/
COPY scripts/examples/content/gen_sft/sft.jsonl /build/scripts/examples/content/gen_sft/
RUN pnpm build

FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/sophus1004/tada"
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" STORAGE_DIR=/data
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.10.9 \
    && useradd --uid 10001 --create-home tada \
    && install -d -o tada -g tada /data
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# 학습·추론 패키지만 미리 설치한다. 모델 가중치는 앱에서 선택해 /data에 받는다.
ARG TORCH_BACKEND=cpu
COPY src/tada/system/model_packages.py ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-hashes --no-emit-project --no-dev -o /tmp/constraints.txt >/dev/null && \
    uv pip install --torch-backend "$TORCH_BACKEND" -c /tmp/constraints.txt \
      $(python -c 'from model_packages import MODEL_PACKAGES; print(*MODEL_PACKAGES)') && \
    python -c 'import torch, torchvision, transformers; print(torch.__version__)'
COPY LICENSE README.md alembic.ini ./
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --inexact
COPY migrations/ migrations/
COPY --from=web /build/web/dist/ web/dist/
USER tada
ENV TADA_CONTAINER=true XDG_RUNTIME_DIR=/home/tada/run
RUN mkdir -m 700 "$XDG_RUNTIME_DIR"
VOLUME ["/data"]
EXPOSE 8000
# DB와 워커를 확인한다. 주기적으로 외부 AI 연결을 검사하지 않는다.
HEALTHCHECK --interval=30s --start-period=60s --start-interval=3s --timeout=10s --retries=3 \
    CMD ["python", "-c", "import json,os,urllib.request as u; url='http://127.0.0.1:'+os.getenv('PORT','8000')+'/api/v1/workers'; exit(0 if json.load(u.urlopen(url,timeout=8))['running'] else 1)"]
CMD ["tada", "--foreground", "--no-browser", "-y"]
