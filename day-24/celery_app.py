
from celery import Celery

celery_app = Celery(
    "day24",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1"
)

@celery_app.task
def add_numbers(a, b):
    return a + b

@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5
)
def unstable_task(self):
    try:
        raise ConnectionError("Temporary service unavailable")

    except ConnectionError as error:
        print("Task failed. Retrying...")
        raise self.retry(exc=error)

import report_tasks