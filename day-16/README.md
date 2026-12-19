# Day 16 --- Production-Ready AI APIs

## Learning objectives

Improve API reliability with validation, error handling, clear
responses, automated tests and external configuration.

## Lessons covered

1.  API input validation with Pydantic.
2.  API error handling.
3.  Professional prediction responses.
4.  Automated API testing with Pytest.
5.  Environment configuration.
6.  Mini-project: Production-ready crypto prediction API.

## Practical project

Enhanced the FastAPI prediction endpoint: - Added Pydantic constraints
for nonnegative `volatility` and `absolute_price_change`. - Confirmed
invalid request bodies are rejected with HTTP 422. - Added controlled
HTTP 500 handling for prediction failures. - Returned a structured
response containing `prediction` and `confidence`. - Added Pytest tests
for the home route, valid prediction, invalid input and response
structure. - Moved model/scaler paths into environment configuration
using `python-dotenv`.

Example environment variables:

``` env
MODEL_PATH=best_model.pth
SCALER_PATH=scaler.pkl
```

## Important concepts

-   Pydantic validates incoming request data before the endpoint logic
    runs.
-   HTTP 422 indicates request validation failed.
-   HTTP 500 indicates an unexpected server-side failure.
-   FastAPI automatically serializes dictionaries to JSON; returning
    `json.dumps()` is usually unnecessary.
-   Tests verify API behavior and help catch regressions.
-   Keep secrets and local configuration out of Git by ignoring `.env`.
-   In production, use structured logging and catch expected exceptions
    thoughtfully rather than relying on broad exception handling alone.

## What I can do now

I can validate API inputs, return structured predictions, test endpoint
behavior and configure model/scaler paths through environment variables.
