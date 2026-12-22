"""add prediction confidence check

Revision ID: 507ec004e0ae
Revises: b979f7e71ed9
Create Date: 2026-12-22 08:46:21.507491

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '507ec004e0ae'
down_revision: Union[str, Sequence[str], None] = 'b979f7e71ed9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_check_constraint(
        "ck_prediction_confidence_range",
        "predictions",
        "confidence >= 0 AND confidence <= 1"
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_prediction_confidence_range",
        "predictions",
        type_="check"
    )
