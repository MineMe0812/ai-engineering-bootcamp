# Day 23 — Background Tasks & Asynchronous Processing

## Overview

Learned asynchronous programming in Python and implemented background processing with FastAPI. Integrated background prediction reporting into the Crypto Trend Prediction API.

## Learning Objectives

- Understand synchronous and asynchronous execution.
- Use Python `async` and `await`.
- Run concurrent tasks with `asyncio.gather()`.
- Implement FastAPI BackgroundTasks.
- Handle and log background task failures.
- Build a background prediction-reporting system.

## Lessons Completed

### Lesson 1 — Synchronous vs Asynchronous Execution
- Compared blocking and background execution.
- Understood why background processing improves API responsiveness.

### Lesson 2 — Python Async and Await
- Created asynchronous functions.
- Used `asyncio.sleep()`.
- Ran asynchronous code with `asyncio.run()`.

### Lesson 3 — Concurrent Execution
- Used `asyncio.gather()`.
- Executed three independent I/O-bound tasks concurrently.
- Reduced total waiting time from approximately 6 seconds to 2 seconds.

### Lesson 4 — FastAPI BackgroundTasks
- Imported FastAPI BackgroundTasks.
- Scheduled background functions with `add_task()`.
- Created a report-saving API endpoint.

### Lesson 5 — Background Task Error Handling
- Used try/except for background task failures.
- Added logging with `logger.info()` and `logger.exception()`.
- Verified successful report creation.

### Lesson 6 — Background Prediction Reporting
- Integrated background tasks into the existing prediction API.
- Saved prediction results in JSON Lines format.
- Created `reports/predictions.jsonl`.
- Verified that predictions were saved successfully.

## API Workflow

1. Receive market data.
2. Run PyTorch model inference.
3. Schedule report saving.
4. Return prediction response.
5. Save prediction report in the background.

## Technologies

- Python 3.10
- asyncio
- FastAPI
- BackgroundTasks
- PyTorch
- JSON Lines
- Python logging

## Important Concepts

- Synchronous vs asynchronous execution
- I/O-bound operations
- Concurrency
- `async` and `await`
- `asyncio.gather()`
- Background processing
- Exception handling
- JSONL reporting

## Production Considerations

FastAPI BackgroundTasks is suitable for lightweight background jobs. For durable processing, retries, and independent workers, a persistent task queue should be considered.

## Project Status

**Completed:** December 21, 2026

**Environment:** Ubuntu 22.04 WSL2, Python 3.10, FastAPI, PyTorch.

**Deployment approach:** Local and provider-independent.
