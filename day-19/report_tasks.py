import json
import logging
import sqlite3
from pathlib import Path

from celery_app import celery_app

logger = logging.getLogger(__name__)

DB_PATH = Path("reports/predictions.db")


@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5
)
def save_prediction_report(self, result):
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)

        prediction_id = result["prediction_id"]
        payload = json.dumps(result)

        with sqlite3.connect(DB_PATH, timeout=30) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO predictions
                (prediction_id, payload)
                VALUES (?, ?)
                """,
                (prediction_id, payload)
            )

        if cursor.rowcount == 0:
            logger.info("Duplicate prediction ignored | id=%s", prediction_id)

            return {
                "status": "duplicate",
                "message": "Prediction already saved"
            }

        logger.info("Prediction report saved | id=%s", prediction_id)

        return {
            "status": "success",
            "message": "Prediction report saved"
        }

    except (OSError, sqlite3.Error) as error:
        logger.exception("Failed to save prediction report")
        raise self.retry(exc=error)