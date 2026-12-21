
from celery import Celery

celery_app = Celery(
    "day24",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1"
)

celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1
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

@celery_app.task(
    bind=True,
    max_retries=2,
    default_retry_delay=2
)
def failing_task(self):
    try:
        raise ConnectionError("Simulated service unavailable")

    except ConnectionError as error:
        raise self.retry(exc=error)

import report_tasks