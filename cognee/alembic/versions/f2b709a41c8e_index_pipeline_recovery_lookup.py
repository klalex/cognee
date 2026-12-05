"""Cover the latest lifecycle row per pipeline run for recovery."""

from alembic import op
from sqlalchemy import inspect

revision = "f2b709a41c8e"
down_revision = "e3f1a9c5b7d2"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_pipeline_runs_recovery_latest"


def upgrade() -> None:
    conn = op.get_bind()
    if conn.dialect.name == "postgresql" and inspect(conn).has_table("pipeline_runs"):
        op.execute(
            f"CREATE INDEX IF NOT EXISTS {INDEX_NAME} ON pipeline_runs "
            "(pipeline_run_id, created_at DESC, id DESC) INCLUDE (status) "
            "WHERE pipeline_name IS NOT NULL"
        )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
