# Day 18 — Docker Compose & Multi-Container Applications

## Learning Objectives

By the end of Day 18, I learned how to:

- Understand why Docker Compose is useful.
- Configure applications using `compose.yaml`.
- Build and run a Dockerized FastAPI application with Docker Compose.
- Pass environment variables into containers.
- Inspect container status and application logs.
- Restart and stop services.
- Run containers in detached mode.
- Troubleshoot Docker permissions.

---

## Lesson 1 — Why Docker Compose Exists

Docker Compose makes it easier to manage applications that use one or more containers.

Without Compose, we can start containers individually using `docker run`.

With Compose, we define our application services in a YAML configuration file and manage them together.

Important commands:

```bash
docker compose up
docker compose down
```

## Lesson 2 — Understanding compose.yaml

Created a `compose.yaml` file to configure the FastAPI application.

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
```

### Explanation

- `services`: Defines the application services.
- `api`: Name of the service.
- `build: .`: Builds the Docker image using the current directory.
- `ports`: Maps the host port to the container port.
- `env_file`: Passes environment variables from `.env` into the container.

Validated the configuration using:

```bash
docker compose config
```

## Lesson 3 — Running the API with Docker Compose

Built and started the API:

```bash
docker compose up --build
```

Also learned to build separately:

```bash
docker compose build
```

Successfully accessed FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Tested the `POST /predict` endpoint and confirmed that the API returned predictions correctly.

## Lesson 4 — Environment Variables and Configuration

Used a `.env` file to configure model paths.

```env
MODEL_PATH=best_model.pth
SCALER_PATH=scaler.pkl
```

Docker Compose passes these variables into the container.

Python reads them using:

```python
import os

MODEL_PATH = os.getenv("MODEL_PATH")
SCALER_PATH = os.getenv("SCALER_PATH")
```

### Important Security Concepts

Three different files serve different purposes:

- `.env`: Stores configuration values.
- `.dockerignore`: Prevents files from being copied into the Docker image.
- `.gitignore`: Prevents files from being committed to Git.

Never commit sensitive credentials or secrets to GitHub.

## Lesson 5 — Container Logs and Troubleshooting

Learned how to inspect and manage Docker Compose services.

### Check running containers

```bash
docker compose ps
```

### View application logs

```bash
docker compose logs api
```

### Follow live logs

```bash
docker compose logs -f api
```

### Restart the API

```bash
docker compose restart api
```

### Stop the application

```bash
docker compose down
```

### Docker Permission Troubleshooting

Encountered a permission error when accessing:

```text
/var/run/docker.sock
```

Fixed it by adding the current Linux user to the Docker group:

```bash
sudo usermod -aG docker $USER
```

Activated the new group membership:

```bash
newgrp docker
```

Verified Docker access:

```bash
docker ps
```

Note: Membership in the Docker group effectively grants root-level privileges.

## Lesson 6 — Day 18 Mini-Project

Managed the FastAPI application using Docker Compose.

### Run in detached mode

```bash
docker compose up -d
```

### Check service status

```bash
docker compose ps
```

### Inspect logs

```bash
docker compose logs api
```

### Restart the API

```bash
docker compose restart api
```

### Stop the application

```bash
docker compose down
```

Successfully managed the application in the background without keeping the terminal occupied.

---

## Important Docker Compose Commands

| Command | Purpose |
|---|---|
| `docker compose config` | Validate and display configuration |
| `docker compose build` | Build service images |
| `docker compose up` | Start services |
| `docker compose up --build` | Build and start services |
| `docker compose up -d` | Start services in background |
| `docker compose ps` | Show service status |
| `docker compose logs api` | Display API logs |
| `docker compose logs -f api` | Follow live logs |
| `docker compose restart api` | Restart API service |
| `docker compose down` | Stop and remove containers and network |

---

## Knowledge Check

**Q1. What is Docker Compose mainly used for?**

Answer: Managing multiple application services using a configuration file.

**Q2. What does `build: .` mean?**

Answer: Build the Docker image using the current directory as the build context.

**Q3. What does `env_file: .env` do?**

Answer: Passes environment variables from the `.env` file into the container.

**Q4. What is the difference between `docker compose up` and `docker compose up -d`?**

Answer: The first runs in the foreground; the second runs in detached mode in the background.

**Q5. How can I inspect application logs?**

Answer:

```bash
docker compose logs api
```

**Q6. What command stops the Compose application?**

Answer:

```bash
docker compose down
```

---

## Day 18 Summary

Today I learned how to manage a Dockerized AI application using Docker Compose.

I successfully:

- Configured `compose.yaml`.
- Built and started my FastAPI Docker application.
- Passed environment variables into the container.
- Tested the prediction API through Swagger.
- Inspected container status and logs.
- Fixed Docker daemon permission issues.
- Restarted and stopped services.
- Ran the application in detached mode.

### What I Can Do Now

I can build, configure, run, monitor, restart, and stop a Dockerized FastAPI machine learning application using Docker Compose.

**Next: Day 19 — Docker Networking, Volumes & Persistent Data.**