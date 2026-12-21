import json
import logging
from pathlib import Path

from celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5
)
def save_prediction_report(self, result):
    report_path = Path("reports/predictions.jsonl")

    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with report_path.open("a") as file:
            file.write(json.dumps(result) + "\n")

        logger.info("Prediction report saved successfully")

        return {
            "status": "success",
            "message": "Prediction report saved"
        }

    except OSError as error:
        logger.exception("Failed to save prediction report")

        raise self.retry(exc=error)