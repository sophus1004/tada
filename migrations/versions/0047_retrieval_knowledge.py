"""검색 원문 버전과 가져온 위치, 지식 초안과 검토 기록

Revision ID: 0047
Revises: 0046
Create Date: 2026-12-21 09:52:27.733295

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0047"
down_revision: str | Sequence[str] | None = "0046"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_unique_constraint(
        op.f("uq_retrieval_documents_dataset_id_id"), "retrieval_documents", ["dataset_id", "id"]
    )
    op.create_table(
        "retrieval_knowledge_runs",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("job_id", sa.BigInteger(), nullable=True),
        sa.Column("plan", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("calls", sa.Integer(), server_default="0", nullable=False),
        sa.Column("tokens", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column(
            "history",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("completed", sa.Boolean(), server_default="false", nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["system_datasets.id"],
            name=op.f("fk_retrieval_knowledge_runs_dataset_id_system_datasets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["system_jobs.id"],
            name=op.f("fk_retrieval_knowledge_runs_job_id_system_jobs"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_retrieval_knowledge_runs")),
        sa.UniqueConstraint(
            "dataset_id", "id", name=op.f("uq_retrieval_knowledge_runs_dataset_id_id")
        ),
        sa.UniqueConstraint("job_id", name=op.f("uq_retrieval_knowledge_runs_job_id")),
    )
    op.create_table(
        "retrieval_knowledge_items",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("content", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("state", sa.Text(), server_default="draft", nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id", "run_id"],
            ["retrieval_knowledge_runs.dataset_id", "retrieval_knowledge_runs.id"],
            name=op.f("fk_retrieval_knowledge_items_dataset_id_retrieval_knowledge_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_retrieval_knowledge_items")),
        sa.UniqueConstraint(
            "dataset_id", "id", name=op.f("uq_retrieval_knowledge_items_dataset_id_id")
        ),
        sa.UniqueConstraint(
            "run_id", "number", name=op.f("uq_retrieval_knowledge_items_run_id_number")
        ),
    )
    op.create_table(
        "retrieval_occurrences",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("import_id", sa.BigInteger(), nullable=False),
        sa.Column("line", sa.BigInteger(), nullable=False),
        sa.Column("field", sa.Text(), nullable=False),
        sa.Column("info", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id", "document_id"],
            ["retrieval_documents.dataset_id", "retrieval_documents.id"],
            name=op.f("fk_retrieval_occurrences_dataset_id_retrieval_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["import_id"],
            ["system_imports.id"],
            name=op.f("fk_retrieval_occurrences_import_id_system_imports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_retrieval_occurrences")),
    )
    op.create_index(
        "ix_occurrence_source", "retrieval_occurrences", ["dataset_id", "document_id"], unique=False
    )
    op.create_index(
        op.f("ix_retrieval_occurrences_import_id"),
        "retrieval_occurrences",
        ["import_id"],
        unique=False,
    )
    op.create_table(
        "retrieval_revisions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("migrated", sa.Boolean(), server_default="false", nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id", "document_id"],
            ["retrieval_documents.dataset_id", "retrieval_documents.id"],
            name=op.f("fk_retrieval_revisions_dataset_id_retrieval_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_retrieval_revisions")),
        sa.UniqueConstraint("dataset_id", "id", name=op.f("uq_retrieval_revisions_dataset_id_id")),
    )
    op.create_index(
        "ix_revision_source",
        "retrieval_revisions",
        ["dataset_id", "document_id", "id"],
        unique=False,
    )
    op.create_table(
        "retrieval_proofs",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("revision_id", sa.BigInteger(), nullable=False),
        sa.Column("leaf_id", sa.BigInteger(), nullable=False),
        sa.Column("start", sa.Integer(), nullable=False),
        sa.Column("end", sa.Integer(), nullable=False),
        sa.Column("invalidated", sa.Boolean(), server_default="false", nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id", "item_id"],
            ["retrieval_knowledge_items.dataset_id", "retrieval_knowledge_items.id"],
            name=op.f("fk_retrieval_proofs_dataset_id_retrieval_knowledge_items"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "revision_id"],
            ["retrieval_revisions.dataset_id", "retrieval_revisions.id"],
            name=op.f("fk_retrieval_proofs_dataset_id_retrieval_revisions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_retrieval_proofs")),
    )
    op.create_index(
        op.f("ix_retrieval_proofs_item_id"), "retrieval_proofs", ["item_id"], unique=False
    )
    op.create_index(
        op.f("ix_retrieval_proofs_leaf_id"), "retrieval_proofs", ["leaf_id"], unique=False
    )
    op.create_index(
        op.f("ix_retrieval_proofs_revision_id"), "retrieval_proofs", ["revision_id"], unique=False
    )

    # 이전 파일에서 병합된 행을 추정하지 않고, 현재 남은 본문을 첫 버전으로 둔다.
    op.execute("""
        INSERT INTO retrieval_revisions(dataset_id,document_id,version,title,text,migrated)
        SELECT dataset_id,id,row_version,title,text,true FROM retrieval_documents
        WHERE source_document_id IS NULL
    """)
    # 직접 편집, 일괄 수정, 도우미, 휴지통을 모두 같은 트랜잭션에서 추적한다.
    op.execute("""
        CREATE FUNCTION retrieval_record_source() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP='UPDATE' THEN
            IF (OLD.text,OLD.title,OLD.trashed_at) IS NOT DISTINCT FROM
               (NEW.text,NEW.title,NEW.trashed_at) THEN RETURN NEW; END IF;
            UPDATE retrieval_proofs SET invalidated=true
              WHERE leaf_id=NEW.id AND NOT invalidated;
          END IF;
          IF NEW.source_document_id IS NULL THEN
            INSERT INTO retrieval_revisions(dataset_id,document_id,version,title,text)
            VALUES (NEW.dataset_id,NEW.id,NEW.row_version,NEW.title,NEW.text);
          END IF;
          RETURN NEW;
        END $$;
    """)
    op.execute("""
        CREATE TRIGGER retrieval_source_changed AFTER INSERT OR UPDATE OF text,title,trashed_at
        ON retrieval_documents FOR EACH ROW EXECUTE FUNCTION retrieval_record_source()
    """)


def downgrade() -> None:
    """추가 테이블과 추적만 제거한다."""
    op.execute("DROP TRIGGER retrieval_source_changed ON retrieval_documents")
    op.execute("DROP FUNCTION retrieval_record_source()")
    op.drop_index(op.f("ix_retrieval_proofs_revision_id"), table_name="retrieval_proofs")
    op.drop_index(op.f("ix_retrieval_proofs_leaf_id"), table_name="retrieval_proofs")
    op.drop_index(op.f("ix_retrieval_proofs_item_id"), table_name="retrieval_proofs")
    op.drop_table("retrieval_proofs")
    op.drop_index("ix_revision_source", table_name="retrieval_revisions")
    op.drop_table("retrieval_revisions")
    op.drop_index(op.f("ix_retrieval_occurrences_import_id"), table_name="retrieval_occurrences")
    op.drop_index("ix_occurrence_source", table_name="retrieval_occurrences")
    op.drop_table("retrieval_occurrences")
    op.drop_table("retrieval_knowledge_items")
    op.drop_table("retrieval_knowledge_runs")
    op.drop_constraint(
        op.f("uq_retrieval_documents_dataset_id_id"), "retrieval_documents", type_="unique"
    )
