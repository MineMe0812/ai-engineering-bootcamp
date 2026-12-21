# Day 24 — Task Queues & Distributed Background Workers

## Overview

Day 24 focused on distributed background processing using Redis and Celery.

The goal was to move background report generation outside the FastAPI application process and create a system where independent workers process tasks asynchronously.

## Learning Objectives

- Understand why distributed task queues are useful.
- Learn how message brokers work.
- Install and run Redis using Docker.
- Connect Python applications to Redis.
- Understand Celery applications and workers.
- Submit background tasks asynchronously.
- Retrieve task results.
- Implement automatic task retries.
- Integrate Celery with FastAPI.
- Build a distributed prediction-reporting system.

## 1. Redis Fundamentals

Started Redis locally using Docker:

```bash
docker run -d \
  --name day24-redis \
  -p 6379:6379 \
  redis:7-alpine
```

Tested Redis:

```bash
docker exec -it day24-redis redis-cli ping
```

Expected output:

```text
PONG
```

Installed the Python client:

```bash
pip install redis
```

Connected Python to Redis and tested:

- `ping()`
- `set()`
- `get()`

## 2. Celery Fundamentals

Installed Celery with Redis support:

```bash
pip install "celery[redis]"
```

Created `celery_app.py`:

```python
from celery import Celery

celery_app = Celery(
    "day24",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1"
)

@celery_app.task
def add_numbers(a, b):
    return a + b
```

Redis database 0 acts as the message broker, while database 1 stores task results.

## 3. Celery Workers

Started a worker:

```bash
celery -A celery_app:celery_app worker \
  --loglevel=info \
  --concurrency=2
```

Verified that the worker registered and executed tasks.

## 4. Task Submission and Results

Submitted tasks using:

```python
task = add_numbers.delay(10, 20)
```

Retrieved the result:

```python
result = task.get(timeout=10)
```

Expected result:

```text
30
```

Learned that `.delay()` sends a task to the broker and `.get()` waits for its result.

## 5. Task Retries and Failure Handling

Implemented retry behavior:

```python
@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5
)
def unstable_task(self):
    try:
        raise ConnectionError(
            "Temporary service unavailable"
        )

    except ConnectionError as error:
        raise self.retry(exc=error)
```

Learned:

- `bind=True`
- `max_retries`
- `default_retry_delay`
- `self.retry()`

Three retries means up to four total attempts, including the initial attempt.

## 6. Distributed Prediction Reporting

Created `report_tasks.py`:

```python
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
        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with report_path.open("a") as file:
            file.write(json.dumps(result) + "\n")

        logger.info(
            "Prediction report saved successfully"
        )

        return {
            "status": "success",
            "message": "Prediction report saved"
        }

    except OSError as error:
        logger.exception(
            "Failed to save prediction report"
        )

        raise self.retry(exc=error)
```

## 7. FastAPI Integration

Integrated Celery into the existing Day 19 prediction API.

Removed FastAPI's in-process `BackgroundTasks` reporting and replaced it with:

```python
from report_tasks import save_prediction_report
```

Inside the prediction endpoint:

```python
save_prediction_report.delay(result)
```

This submits the reporting task to Redis for independent processing.

## 8. Final Architecture

```text
Client
  |
  v
FastAPI
  |
  | Prediction
  |
  +------> Return prediction response
  |
  v
Redis Message Broker
  |
  v
Celery Worker
  |
  v
reports/predictions.jsonl
```

## 9. Running the Application

Start Redis if it is not already running:

```bash
docker start day24-redis
```

Start the Celery worker from `day-19`:

```bash
cd ~/ai-engineering-bootcamp/day-19

source ../day-05/.venv/bin/activate

celery -A celery_app:celery_app worker \
  --loglevel=info \
  --concurrency=2
```

Start FastAPI in another terminal:

```bash
cd ~/ai-engineering-bootcamp/day-19

source ../day-05/.venv/bin/activate

uvicorn main:app --reload
```

Open Swagger:

http://127.0.0.1:8000/docs

## 10. Key Concepts Learned

| Concept | Purpose |
|---|---|
| Redis | Stores and distributes task messages |
| Message broker | Transfers tasks between applications |
| Celery | Manages distributed background tasks |
| Celery Worker | Executes registered tasks |
| `.delay()` | Submits tasks asynchronously |
| `.get()` | Retrieves task results |
| `self.retry()` | Schedules another task attempt |
| JSONL | Stores records as individual JSON lines |

## Production Considerations

- Redis persistence and reliability configuration matter.
- Task retries should be limited and carefully designed.
- Tasks should ideally be idempotent.
- Workers should be monitored independently.
- Result expiration and storage should be configured.
- Shared storage is needed if multiple workers must write to the same report destination.

## Day 24 Completion

Successfully built a distributed prediction-reporting system using FastAPI, Redis, and Celery.

The prediction API now delegates report generation to an independent Celery worker rather than executing the reporting operation inside the API process.

**Technologies:** Python, FastAPI, Redis, Celery, Docker, PyTorch, JSONL, Ubuntu WSL2.