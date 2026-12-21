# Day 21 — Cloud Infrastructure & Deployment Foundations

## Overview

Day 21 introduced cloud computing fundamentals and the architecture required to deploy a Dockerized AI application to a cloud environment.

The practical work focused on preparing and verifying the existing Crypto Trend Prediction API for a future AWS deployment.

**Cloud provider studied:** Amazon Web Services (AWS)

**Project:** Crypto Trend Prediction API

**Status:** Cloud-ready Docker image prepared locally. No AWS resources created.

---

## Learning Objectives

- Understand cloud computing service models.
- Understand virtual machines and remote access.
- Learn fundamental cloud networking concepts.
- Understand container registries.
- Learn the architecture of cloud application deployment.
- Prepare an existing Docker application for cloud deployment.

---

## Lesson 1 — Cloud Computing Fundamentals

Learned the three major cloud service models.

| Model | Description |
|---|---|
| IaaS | Infrastructure as a Service |
| PaaS | Platform as a Service |
| SaaS | Software as a Service |

### AWS Services

| Service | Purpose |
|---|---|
| Amazon EC2 | Virtual machines |
| Amazon S3 | Object storage |
| Amazon ECR | Container image registry |
| Amazon RDS | Managed relational databases |

Also reviewed equivalent services from Microsoft Azure and Google Cloud.

---

## Lesson 2 — Virtual Machines

Learned that a virtual machine is a software-based computer running on physical server infrastructure.

Studied Amazon EC2 and its configuration:

- Operating system
- CPU and RAM
- Storage
- Networking
- Security rules

### SSH

SSH (Secure Shell) provides secure remote access to another computer.

Example:

```bash
ssh -i my-key.pem ubuntu@EC2_PUBLIC_IP
```

---

## Lesson 3 — Cloud Networking Fundamentals

Studied four important networking concepts:

1. Public IP address
2. Private IP address
3. Firewall
4. Network ports

### FastAPI Example

| Component | Value |
|---|---|
| Public IP | Example: 52.10.20.30 |
| API port | 8000 |
| Protocol | HTTP |
| Example endpoint | http://52.10.20.30:8000/docs |

Learned that cloud security groups control incoming and outgoing network traffic.

Important ports:

| Port | Purpose |
|---|---|
| 22 | SSH |
| 80 | HTTP |
| 443 | HTTPS |
| 8000 | FastAPI development/API port |

Production deployments should use HTTPS and appropriate access controls.

---

## Lesson 4 — Container Registries

Learned the purpose of Amazon ECR (Elastic Container Registry).

A container registry stores and distributes Docker images.

### Deployment Workflow

1. Build a Docker image locally.
2. Push the image to Amazon ECR.
3. Connect to an EC2 instance.
4. Pull the image from ECR.
5. Run the Docker container on EC2.

Example commands:

```bash
docker build -t crypto-trend-api .
```

```bash
docker tag crypto-trend-api:latest YOUR_ECR_URI:latest
```

```bash
docker push YOUR_ECR_URI:latest
```

On the EC2 server:

```bash
docker pull YOUR_ECR_URI:latest
```

---

## Lesson 5 — Cloud Deployment Architecture

Studied the architecture of a Dockerized AI API deployment.

```text
Internet
   |
   v
Security Group / Firewall
   |
   v
Amazon EC2
   |
   v
Docker Container
   |
   v
FastAPI Application
   |
   v
AI Prediction Model
```

Amazon ECR stores the Docker image that EC2 downloads.

### Responsibilities

- ECR: Stores Docker images.
- EC2: Provides cloud computing infrastructure.
- Docker: Runs the application container.
- FastAPI: Exposes prediction endpoints.
- Security Groups: Control network access.

---

## Lesson 6 — Prepare the API for Cloud Deployment

Reviewed the existing project in `day-19`.

### Project Components

| File | Purpose |
|---|---|
| Dockerfile | Builds the Docker image |
| compose.prod.yaml | Production-style Compose configuration |
| main.py | FastAPI application |
| model.py | Neural network architecture |
| prediction_pipeline.py | Model inference pipeline |
| config.py | Environment configuration |
| best_model.pth | Trained PyTorch model |
| scaler.pkl | Fitted feature scaler |
| requirements.txt | Python dependencies |
| test_main.py | API tests |
| .dockerignore | Excludes unnecessary build files |
| .env | Runtime environment configuration |

### Dockerfile Review

Verified:

- Python 3.10 slim base image.
- Dependencies installed without pip cache.
- Dedicated non-root application user.
- Application directory ownership assigned to `appuser`.
- Container runs as `appuser`.
- Port 8000 exposed.
- Docker health check configured.
- Uvicorn listens on `0.0.0.0`.

### Production Compose Review

Verified:

- Image build configuration.
- Port mapping `8000:8000`.
- Environment variables loaded through `.env`.
- Restart policy `unless-stopped`.
- Memory limit of 512 MB.
- CPU limit of 1.0.
- Health check configuration.

### Docker Ignore Review

Verified that unnecessary and sensitive files are excluded:

```text
.venv/
__pycache__/
.pytest_cache/
.git/
.env
*.pyc
*.pyo
*.pyd
.DS_Store
.vscode/
.cursor/
```

Important distinction:

- `.dockerignore` excludes files from the Docker build context.
- `.gitignore` excludes files from Git commits.

---

## Practical Exercise — Build Cloud-Ready Image

Built a separate Docker image for the upcoming cloud deployment workflow.

```bash
docker build -t crypto-trend-api:cloud .
```

Verified the image:

```bash
docker images crypto-trend-api
```

### Build Result

| Property | Result |
|---|---|
| Image name | crypto-trend-api |
| Tag | cloud |
| Image ID | 5b7eb9b2fa04 |
| Virtual image size | 1.75 GB |
| Additional disk usage | 374 MB |

### Security Verification

Checked the configured Docker user:

```bash
docker run --rm crypto-trend-api:cloud whoami
```

Output:

```text
appuser
```

Inspected the image configuration:

```bash
docker inspect crypto-trend-api:cloud --format '{{.Config.User}}'
```

Output:

```text
appuser
```

Both checks passed.

---

## Key Concepts Learned

- IaaS, PaaS, and SaaS.
- AWS EC2, S3, ECR, and RDS.
- Virtual machines.
- SSH remote access.
- Public and private IP addresses.
- Security groups and firewall rules.
- Network ports.
- Container registries.
- Docker image tagging and distribution.
- Cloud deployment architecture.
- Docker security and non-root execution.
- Preparing an application for cloud deployment.

---

## Final Result

Successfully prepared and verified a cloud-oriented Docker image:

```text
crypto-trend-api:cloud
```

The image includes:

- FastAPI application.
- PyTorch prediction model.
- Fitted scaler.
- Non-root execution.
- Health check.
- Production-oriented container configuration.

**Important:** The image was built and verified locally. It has not yet been pushed to Amazon ECR or deployed to EC2.

No paid AWS infrastructure was created during Day 21.

---

## Next Step — Day 22

**AWS Container Registry and Cloud Deployment**

Planned topics:

1. AWS account and security fundamentals.
2. ECR repository creation and cost considerations.
3. AWS authentication and permissions.
4. Docker image tagging and pushing to ECR.
5. Preparing an EC2 deployment.
6. Running the AI prediction API in the cloud.

---

**Day 21 Status: COMPLETED**