# Day 27 — PostgreSQL Engineering

## Overview

Built a PostgreSQL-backed database foundation for an AI Crypto Prediction Platform using PostgreSQL, SQLAlchemy, Alembic, Docker, and FastAPI.

## Technologies

- PostgreSQL 17
- Docker and persistent Docker volumes
- SQLAlchemy 2.0
- Psycopg 3
- Alembic
- FastAPI
- Pydantic
- Pytest

## Database Setup

PostgreSQL runs locally in Docker.

- Database: `ai_predictions`
- User: `ai_user`
- Port: `5432`
- Persistent volume: `ai_prediction_postgres_data`

The Docker volume preserves database files when the container is removed or recreated.

## Database Models

Implemented three related models:

- **User** — stores usernames and email addresses.
- **CryptoAsset** — stores supported crypto assets.
- **Prediction** — stores predictions, confidence scores, timestamps, and foreign keys.

Seeded assets:

- BTC — Bitcoin
- ETH — Ethereum
- SOL — Solana

Created a test user and persisted prediction records.

## Database Integrity

Implemented database-level constraints:

- Unique usernames and asset symbols.
- Foreign key relationships.
- Unique prediction constraint.
- Confidence check constraint: `0 <= confidence <= 1`.
- Index on `predictions.asset_id`.

Verified that PostgreSQL rejects invalid confidence values directly at the database level.

## Migrations

Configured Alembic to manage PostgreSQL schema changes.

Created migrations for:

1. Initial prediction platform tables.
2. Prediction uniqueness constraint.
3. Asset ID index.
4. Prediction confidence check constraint.

Database schema is managed through migrations rather than automatic table creation.

## FastAPI Integration

Implemented endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/predictions` | List predictions |
| GET | `/predictions/{symbol}` | Filter predictions by asset |
| POST | `/users/{username}/predictions` | Create a prediction |

Added:

- Query filtering.
- Pagination using `skip` and `limit`.
- Input validation.
- Database session dependency.
- Relationship loading.
- Duplicate prevention.

## Connection Pooling

Configured SQLAlchemy connection pooling:

- Pool size: 5
- Maximum overflow: 10
- Pool timeout: 30 seconds
- Pool recycle: 1800 seconds
- Pre-ping enabled.

Tested session cleanup and connection pool behavior.

## Transactions and Query Optimization

Practiced:

- Commit and rollback.
- Transaction failure handling.
- Unique constraint enforcement.
- PostgreSQL indexes.
- `EXPLAIN ANALYZE`.
- Query planning and index selection.

## Backup and Monitoring

Created a PostgreSQL SQL backup using `pg_dump`.

Explored:

- Active database connections.
- `pg_stat_activity`.
- `max_connections`.
- Database connection usage.

Backups are kept locally and excluded from Git.

## Environment Variables

Database credentials are stored in `.env`, not in source code.

Example configuration:

```env
DATABASE_URL=postgresql+psycopg://ai_user:YOUR_PASSWORD@localhost:5432/ai_predictions
```

Never commit `.env` or database backup files.

## Key Learning Outcomes

- Set up PostgreSQL with Docker.
- Connected PostgreSQL to SQLAlchemy.
- Designed relational database models.
- Managed schema changes using Alembic.
- Enforced database integrity.
- Integrated PostgreSQL with FastAPI.
- Implemented pagination and filtering.
- Configured connection pooling.
- Practiced transactions, indexes, backups, and monitoring.

## Project Direction

This database foundation will support the long-term multi-asset AI crypto prediction bot for Polymarket.

Future development will integrate real market data, AI forecasting, market probability analysis, and prediction history.

**Day 27 completed: PostgreSQL Engineering.**