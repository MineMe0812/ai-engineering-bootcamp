# Day 20 — Docker Production Best Practices & Deployment

## Learning Objectives

- Understand Docker image optimization.
- Apply Docker security best practices.
- Configure development and production environments.
- Implement Docker health checks.
- Manage container CPU and memory resources.
- Deploy a production-style API using Docker Compose.

## 1. Docker Image Optimization

### Concepts
- Docker image layers.
- Layer caching.
- `.dockerignore`.
- Multi-stage builds.
- Dependency optimization.

### Commands

```bash
docker images
docker image inspect crypto-trend-api
docker history crypto-trend-api:optimized
docker build -t crypto-trend-api:optimized .
```

### Key Learning

Copying `requirements.txt` before application code allows Docker to reuse cached dependency layers when application code changes.

The dependency installation layer was approximately 1.24 GB, with PyTorch contributing significantly to the image size.

A `.dockerignore` file excludes unnecessary files from the build context.

## 2. Docker Security Best Practices

### Concepts
- Root vs non-root users.
- Principle of least privilege.
- Container security.
- Environment secrets.

### Dockerfile implementation

```dockerfile
RUN useradd --create-home appuser
RUN chown -R appuser:appuser /app

USER appuser
```

### Verification

```bash
docker run --rm crypto-trend-api:secure whoami
```

Expected output:

```text
appuser
```

### Key Learning

Running containers as non-root users reduces the privileges available to a compromised application.

## 3. Production Environment Configuration

### Concepts
- Environment variables.
- Development vs production configuration.
- Debug mode.
- Configuration separation.

### Example `.env`

```env
APP_ENV=production
DEBUG=false
MODEL_PATH=best_model.pth
SCALER_PATH=scaler.pkl
```

### Python configuration

```python
import os
from dotenv import load_dotenv

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development")
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

MODEL_PATH = os.getenv("MODEL_PATH", "best_model.pth")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")
```

### Verification

```bash
python config.py
```

### Key Learning

Environment variables allow configuration to change without modifying application code.

Never commit secrets to Git or bake them into Docker images.

## 4. Docker Health Checks

### Dockerfile implementation

```dockerfile
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')"
```

### Commands

```bash
docker ps

docker inspect --format='{{.State.Health.Status}}' crypto-api-health

docker inspect --format='{{json .State.Health}}' crypto-api-health
```

### Health states

- `starting`
- `healthy`
- `unhealthy`

### Key Learning

A running container is not necessarily a healthy application. Health checks verify application availability.

An unhealthy status does not automatically restart a container.

## 5. Container Resource Management

### Concepts
- CPU limits.
- Memory limits.
- Resource monitoring.
- Container statistics.

### Example

```bash
docker run -d \
  --name crypto-api-limited \
  --memory="512m" \
  --cpus="1.0" \
  --env-file .env \
  -p 8001:8000 \
  crypto-trend-api:healthcheck
```

### Monitoring

```bash
docker stats crypto-api-limited
```

### Observed results

- CPU usage: approximately 0.21%.
- Memory usage: approximately 197.9 MiB.
- Memory limit: 512 MiB.
- CPU limit: 1 CPU.

### Key Learning

Docker resource limits help prevent one container from consuming excessive host resources.

## 6. Production Deployment Project

Created a separate production Compose configuration: `compose.prod.yaml`.

### Configuration

```yaml
services:
  api:
    build: .
    image: crypto-trend-api:production
    container_name: crypto-api-production

    ports:
      - "8000:8000"

    env_file:
      - .env

    restart: unless-stopped

    mem_limit: 512m
    cpus: 1.0

    healthcheck:
      test:
        - CMD
        - python
        - -c
        - "import urllib.request; urllib.request.urlopen('http://localhost:8000/')"
      interval: 30s
      timeout: 5s
      start_period: 10s
      retries: 3
```

### Deployment commands

Validate configuration:

```bash
docker compose -f compose.prod.yaml config
```

Build and launch:

```bash
docker compose -f compose.prod.yaml up -d --build
```

Check status:

```bash
docker compose -f compose.prod.yaml ps
```

Monitor resources:

```bash
docker stats crypto-api-production
```

Check health:

```bash
docker inspect --format='{{.State.Health.Status}}' crypto-api-production
```

Stop deployment:

```bash
docker compose -f compose.prod.yaml down
```

## 7. Final API Test

Swagger documentation:

```text
http://localhost:8000/docs
```

Sample prediction input:

```json
{
  "price_change": 0.025,
  "volume_change": 0.15,
  "volatility": 0.035,
  "price_volume_interaction": 0.00375,
  "absolute_price_change": 0.025
}
```

Successful response:

```json
{
  "prediction": "UP",
  "confidence": 0.9773
}
```

The API successfully loaded the model, processed input, and returned a prediction while running as a non-root user.

## 8. Knowledge Check

1. Why does Docker layer caching improve build speed?
2. What is the benefit of running as a non-root user?
3. Why use environment variables for production configuration?
4. What does Docker do when health checks repeatedly fail?
5. What does `--memory="512m"` control?
6. What is the purpose of Docker Compose?

## 9. Important Commands

```bash
docker images
docker ps -a
docker stats
docker history crypto-trend-api
docker compose -f compose.prod.yaml config
docker compose -f compose.prod.yaml up -d --build
docker compose -f compose.prod.yaml ps
docker compose -f compose.prod.yaml down
```

## 10. Day 20 Summary

Completed Docker production best practices and a production-style local deployment.

Practical achievements:

- Inspected Docker image layers.
- Improved Docker build context.
- Created a non-root application user.
- Verified container user permissions.
- Implemented environment-specific configuration.
- Added Docker health checks.
- Applied CPU and memory limits.
- Deployed the API with Docker Compose.
- Successfully tested the prediction endpoint.

**Day 20 Status: COMPLETED**

**Next:** Day 21 — Begin the next stage of AI Engineering: deployment, cloud infrastructure, and production AI systems.

Note: This project demonstrates a production-style local deployment. Public hosting, HTTPS, external secret management, and production monitoring are additional steps.