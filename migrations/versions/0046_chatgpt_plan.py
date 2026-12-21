"""시스템 모델에 ChatGPT 구독 등록 식별자를 추가한다. 인증 토큰은 DB 밖에 둔다."""

import sqlalchemy as sa
from alembic import op

revision = "0046"
down_revision = "0045"
branch_labels = None
depends_on = None

TABLE = "system_connections"
BASE = "'openai', 'vllm', 'anthropic', 'google', 'xai'"


def _providers(values: str) -> None:
    name = op.f("ck_system_connections_provider")
    op.drop_constraint(name, TABLE, type_="check")
    op.create_check_constraint(name, TABLE, f"provider IN ({values})")


def upgrade() -> None:
    op.add_column(TABLE, sa.Column("chatgpt_profile", sa.Uuid(), nullable=True))
    op.create_unique_constraint(
        op.f("uq_system_connections_chatgpt_profile"), TABLE, ["chatgpt_profile"]
    )
    _providers(BASE + ", 'chatgpt'")


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text("SELECT count(*) FROM system_connections WHERE provider='chatgpt'")
    ):
        raise RuntimeError("먼저 설정에서 ChatGPT 모델 연결을 삭제해 주세요.")
    _providers(BASE)
    op.drop_column(TABLE, "chatgpt_profile")
