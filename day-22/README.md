# Day 22 — Production API Monitoring & Observability

## Overview

Built a basic monitoring and observability system for the Crypto Trend Prediction API using Python logging, FastAPI middleware, and custom metrics.

## Learning Objectives

- Understand application logging and log levels.
- Implement structured logging.
- Create health and readiness endpoints.
- Measure API request latency.
- Track exceptions and application errors.
- Build a basic monitoring metrics endpoint.

## Lessons Completed

### Lesson 1 — Python Logging
- Used Python's built-in `logging` module.
- Learned DEBUG, INFO, WARNING, ERROR, and CRITICAL levels.
- Created a module-level logger.

### Lesson 2 — Structured Logging
- Added timestamps and log formatting.
- Logged prediction results, confidence, and inference duration.
- Avoided logging raw sensitive input data.

### Lesson 3 — Health and Readiness Checks
- Created `/health/ready`.
- Loaded the model and scaler once during application startup.
- Implemented readiness based on actual model and scaler availability.
- Learned fail-fast behavior.

### Lesson 4 — Request Latency Monitoring
- Implemented FastAPI HTTP middleware.
- Measured request processing time using `time.perf_counter()`.
- Logged HTTP method, path, status code, and duration.

### Lesson 5 — Error Tracking
- Used `logger.exception()` to capture tracebacks.
- Added startup exception logging.
- Preserved application failure behavior when model loading fails.

### Lesson 6 — Monitoring Metrics
- Created in-memory request counters.
- Tracked total, successful, and failed requests.
- Calculated average request latency.
- Created `GET /metrics`.
- Verified that invalid requests (HTTP 422) are counted as failures.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Home |
| GET | `/health/ready` | Model readiness |
| GET | `/metrics` | Monitoring metrics |
| POST | `/predict` | Crypto trend prediction |

## Example Metrics Response

```json
{
  "total_requests": 4,
  "successful_requests": 3,
  "failed_requests": 1,
  "average_latency_ms": 2.06
}
```

## Important Concepts

- Logging vs monitoring
- Liveness vs readiness
- Middleware
- Request latency
- Exception tracebacks
- In-memory metrics
- HTTP status codes
- Fail-fast behavior

## Limitations

- Metrics reset when the application restarts.
- Metrics are stored in memory.
- Counters are not shared across multiple application workers.
- The metrics endpoint is a basic custom implementation, not a Prometheus exporter.
- Production monitoring would benefit from persistent metrics storage and monitoring tools.

## Project Status

**Completed:** December 21, 2026

**Environment:** Ubuntu 22.04 WSL2, Python 3.10, FastAPI, PyTorch, Docker.

**Deployment approach:** Local and provider-independent.
