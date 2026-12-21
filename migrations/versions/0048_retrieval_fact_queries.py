"""확정한 사실에서 만든 검색 질문의 검토와 근거 연결."""

import sqlalchemy as sa
from alembic import op

revision = "0048"
down_revision = "0047"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "retrieval_fact_questions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("evidence_key", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.String(64), nullable=False),
        sa.Column("model", sa.Text()),
        sa.Column(
            "query_id",
            sa.BigInteger(),
            sa.ForeignKey("retrieval_queries.id", ondelete="CASCADE"),
            unique=True,
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "run_id"],
            ["retrieval_knowledge_runs.dataset_id", "retrieval_knowledge_runs.id"],
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("run_id", "text_hash"),
    )
    op.create_index(
        "ix_retrieval_fact_questions_dataset_id", "retrieval_fact_questions", ["dataset_id"]
    )


def downgrade() -> None:
    op.drop_table("retrieval_fact_questions")
