# Day 26 — Production Data Storage & Database Engineering

## Overview

Learned how to integrate SQLAlchemy with FastAPI, manage relational data, handle database transactions, validate requests, test database operations, and manage schema changes with Alembic.

**Database:** SQLite  
**ORM:** SQLAlchemy 2.0.59  
**API:** FastAPI  
**Migrations:** Alembic  
**Testing:** Pytest

## Learning Objectives

- Understand relational database relationships.
- Work with SQLAlchemy models, engines, and sessions.
- Perform database CRUD operations.
- Implement one-to-many relationships.
- Use foreign keys and database indexes.
- Understand transactions and ACID principles.
- Integrate database sessions into FastAPI.
- Validate API input with Pydantic.
- Test database operations using an isolated SQLite database.
- Manage schema changes with Alembic migrations.

## Lessons Completed

### 1. Relational Database Concepts
- Primary keys and foreign keys.
- Relational database structure.
- One-to-many relationships.

### 2. SQLAlchemy Fundamentals
- SQLAlchemy 2.0 declarative models.
- Database engines and sessions.
- Creating tables from model metadata.

### 3. CRUD Operations
- Insert prediction records.
- Read prediction records.
- Update prediction confidence.
- Delete prediction records.

### 4. Relationships and Indexes
- Created `User` and `Prediction` models.
- Connected users and predictions using a foreign key.
- Implemented SQLAlchemy relationships with `back_populates`.
- Used `selectinload` to load related predictions.
- Created an index on `predictions.user_id`.

### 5. Transactions
- Committed successful database operations.
- Rolled back failed transactions.
- Learned the purpose of ACID properties.

### 6. FastAPI Database Integration
- Created a database session dependency using `Depends`.
- Implemented an endpoint to retrieve user prediction history.
- Implemented an endpoint to create predictions.
- Used Pydantic response models.

### 7. Input Validation
- Restricted prediction values to `UP`, `DOWN`, and `SIDEWAYS`.
- Validated confidence between `0.0` and `1.0`.
- Verified invalid requests return HTTP 422.

### 8. Database Testing
- Used an isolated in-memory SQLite database.
- Tested user and prediction creation.
- Tested duplicate username rejection.
- Verified database constraints using Pytest.

### 9. Alembic Migrations
- Initialized Alembic.
- Connected Alembic to SQLAlchemy model metadata.
- Generated and applied a baseline migration.
- Added an optional email column to the User model.
- Generated and applied the `add user email` migration.
- Verified the current migration revision.

## Project Structure

```text
day-26/
├── .gitignore
├── README.md
├── alembic.ini
├── models.py
├── database.py
├── main.py
├── insert_prediction.py
├── read_predictions.py
├── update_prediction.py
├── delete_prediction.py
├── insert_related.py
├── read_user_predictions.py
├── create_index.py
├── transaction_demo.py
├── test_database.py
└── migrations/
    ├── env.py
    ├── script.py.mako
    ├── README
    └── versions/
        ├── 1fe39210fe54_baseline.py
        └── be1866b5ce6b_add_user_email.py
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/users/{username}/predictions` | Retrieve a user's prediction history |
| POST | `/users/{username}/predictions` | Create a prediction for a user |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Important Commands

Run the API:

```bash
uvicorn main:app --reload
```

Run database tests:

```bash
pytest -v
```

Check the current Alembic revision:

```bash
alembic current
```

Generate a migration:

```bash
alembic revision --autogenerate -m "migration description"
```

Apply migrations:

```bash
alembic upgrade head
```

Roll back one migration:

```bash
alembic downgrade -1
```

## Final Verification

- [x] SQLAlchemy models created.
- [x] SQLite database created.
- [x] CRUD operations tested.
- [x] User-prediction relationship implemented.
- [x] Foreign key and index created.
- [x] Transactions and rollback tested.
- [x] FastAPI database integration working.
- [x] Pydantic validation working.
- [x] Pytest database tests passed.
- [x] Alembic migrations applied.
- [x] Existing Alice prediction records preserved.
- [x] SQLite database files excluded from Git.

## Database Strategy

SQLite was selected for learning and local development.

PostgreSQL is planned for the more production-oriented FastAPI and blockchain projects. The application will eventually be adapted to use PostgreSQL.

GraphQL is a separate API technology, not a database replacement.

**Important:** The baseline migration was generated against an already-existing database, so it records the starting point rather than creating the original tables from scratch. A complete initial schema migration will be needed for fresh database deployments.

## Key Takeaways

- SQLAlchemy provides Python models and database session management.
- Foreign keys and relationships connect related records.
- Transactions protect database consistency.
- FastAPI dependencies provide database sessions to API requests.
- Pydantic validates incoming data.
- Pytest helps verify database behavior.
- Alembic tracks and applies database schema changes.

**Day 26 completed — SQLAlchemy, FastAPI database integration, testing, and migrations.**