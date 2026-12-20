# Day 19 — Docker Networking, Volumes & Persistent Data

## Learning Objectives

By the end of Day 19, I learned how to:

- Understand Docker networking.
- Understand communication between containers.
- Use Docker Compose service names for container discovery.
- Inspect Docker networks.
- Understand Docker bridge networks.
- Understand Docker volumes and persistent storage.
- Compare named volumes and bind mounts.
- Create, inspect, and manage Docker volumes.
- Preserve data when containers are removed and recreated.

---

## Lesson 1 — Docker Networking

Docker networking allows containers to communicate with each other.

Real-world applications often contain multiple services:

- FastAPI: Handles API requests.
- Redis: Caches data.
- PostgreSQL: Stores application data.

These services run in separate containers but can communicate through Docker networks.

### Service Discovery

Docker Compose automatically creates a network for an application.

Containers connected to the same Compose network can communicate using their service names.

Example:

```yaml
services:
  api:
    build: .

  redis:
    image: redis:alpine
```

The FastAPI application can connect to Redis using:

```python
redis_host = "redis"
redis_port = 6379
```

Important concepts:

- `localhost` refers to the current container.
- `127.0.0.1` refers to the current container.
- `redis` refers to the Redis service.

Docker Compose provides automatic DNS resolution using service names.

---

## Lesson 2 — Inspect Docker Networks

Learned how to inspect Docker networks.

### List networks

```bash
docker network ls
```

### Inspect a network

```bash
docker network inspect day-18_default
```

Important network properties:

- `Name`: Network name.
- `Driver`: Network driver.
- `Subnet`: Network IP range.
- `Gateway`: Network gateway.
- `Containers`: Containers connected to the network.

### Bridge Network

Docker Compose normally creates a bridge network for an application.

Containers connected to the same bridge network can communicate with each other.

### Important Observation

After running:

```bash
docker compose down
```

Docker Compose removes the project's default network.

Running:

```bash
docker compose up -d
```

recreates the network and starts the services.

---

## Lesson 3 — Docker Volumes

Docker volumes provide persistent storage for containers.

Without persistent storage, data stored only in a container's writable layer can be lost when the container is removed.

Volumes allow data to exist independently of a container's lifecycle.

Common use cases:

- PostgreSQL database records.
- Redis persistent data.
- Application reports.
- Uploaded files.
- Other application data.

### Create a volume

```bash
docker volume create ai_data
```

### List volumes

```bash
docker volume ls
```

### Inspect a volume

```bash
docker volume inspect ai_data
```

### Remove a volume

```bash
docker volume rm ai_data
```

Important: Removing a volume can permanently delete its stored data.

---

## Lesson 4 — Bind Mounts vs Named Volumes

Learned the differences between two Docker storage types.

### Named Volume

Docker manages the storage location.

Example:

```yaml
services:
  database:
    image: postgres:17
    volumes:
      - database_data:/var/lib/postgresql/data

volumes:
  database_data:
```

Common uses:

- Database persistence.
- Redis persistence.
- Production application data.

### Bind Mount

Maps a specific host directory into a container.

Example:

```yaml
services:
  api:
    build: .
    volumes:
      - ./models:/app/models
```

Common uses:

- Sharing source code.
- Development workflows.
- Accessing local files inside containers.

### Comparison

| Feature | Named Volume | Bind Mount |
|---|---|---|
| Managed by | Docker | User |
| Host location | Docker-managed | Explicit path |
| Persistence | Yes | Yes |
| Common use | Database storage | Development files |

For production database storage, named volumes are generally preferred.

For development, bind mounts are useful because local file changes are immediately visible inside the container.

Note: File changes do not automatically restart the application unless a reload mechanism is configured.

---

## Lesson 5 — Create and Manage a Docker Volume

Created a named volume:

```bash
docker volume create ai_data
```

Inspected it:

```bash
docker volume inspect ai_data
```

### Persistence Experiment

Started a temporary Alpine container and wrote a file into the volume:

```bash
docker run --rm \
  -v ai_data:/data \
  alpine \
  sh -c "echo 'Docker persistence works' > /data/test.txt"
```

Started another container and read the same file:

```bash
docker run --rm \
  -v ai_data:/data \
  alpine \
  cat /data/test.txt
```

Expected output:

```text
Docker persistence works
```

The first container was automatically removed, but the data remained in the named volume.

---

## Lesson 6 — Day 19 Mini-Project

### Objective

Configure the FastAPI application to use persistent storage for prediction reports.

Created the Day 19 project by copying Day 18:

```bash
cd ~/ai-engineering-bootcamp

mkdir day-19
cp -r day-18/. day-19/

cd day-19
```

### Updated compose.yaml

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
    volumes:
      - prediction_data:/app/reports

volumes:
  prediction_data:
```

### Explanation

- `prediction_data`: Named Docker volume.
- `/app/reports`: Directory inside the API container.
- Docker manages the volume independently of the container.

Docker Compose created the actual volume with the project-prefixed name:

```text
day-19_prediction_data
```

### Validate Configuration

```bash
docker compose config
```

### Start the Application

```bash
docker compose up -d --build
```

### Write a Test File

```bash
docker compose exec api sh -c "echo 'AI prediction data persists' > /app/reports/test.txt"
```

### Read the File

```bash
docker compose exec api cat /app/reports/test.txt
```

Expected output:

```text
AI prediction data persists
```

### Remove the Container

```bash
docker compose down
```

### Recreate the Container

```bash
docker compose up -d
```

### Verify Persistent Storage

```bash
docker compose exec api cat /app/reports/test.txt
```

Expected output:

```text
AI prediction data persists
```

**Result:** Successfully demonstrated that a named volume preserves data even after the original container is removed and recreated.

---

## Troubleshooting

### 1. Network Not Found

Encountered:

```text
network day-18_default not found
```

Cause: The network had been removed by `docker compose down`.

Solution:

```bash
docker compose up -d
```

### 2. Docker Port Already Allocated

Encountered:

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

Cause: The Day 18 API was still using host port 8000.

Solution:

```bash
cd ~/ai-engineering-bootcamp/day-18

docker compose down

cd ~/ai-engineering-bootcamp/day-19

docker compose up -d --build
```

Important: Two containers cannot simultaneously bind to the same host port.

---

## Important Docker Commands

| Command | Purpose |
|---|---|
| `docker network ls` | List Docker networks |
| `docker network inspect NAME` | Inspect a network |
| `docker volume create NAME` | Create a named volume |
| `docker volume ls` | List volumes |
| `docker volume inspect NAME` | Inspect a volume |
| `docker volume rm NAME` | Remove a volume |
| `docker compose config` | Validate Compose configuration |
| `docker compose up -d` | Start services in background |
| `docker compose down` | Stop and remove containers and network |
| `docker compose exec api sh` | Open a shell inside the API container |

### Important Warning

Avoid:

```bash
docker compose down -v
```

unless you intentionally want to remove Compose-managed named volumes and their data.

---

## Knowledge Check

**Q1. How do containers communicate inside a Docker Compose network?**

Answer: Using their service names through Docker's internal DNS.

**Q2. What does `localhost` refer to inside a container?**

Answer: The current container itself.

**Q3. What happens to a named volume when its container is removed?**

Answer: The volume normally remains available.

**Q4. Which storage type is useful for sharing local source code with a container?**

Answer: Bind mount.

**Q5. Which storage type is generally preferred for production database persistence?**

Answer: Named volume.

**Q6. What command lists Docker volumes?**

Answer:

```bash
docker volume ls
```

**Q7. What happens to a named volume after `docker compose down`?**

Answer: Normally it remains available. `docker compose down -v` can remove Compose-managed named volumes.

---

## Day 19 Summary

Today I learned how Docker networking and persistent storage work.

I successfully:

- Understood Docker bridge networking.
- Learned container-to-container communication.
- Used service names for container discovery.
- Inspected Docker networks.
- Created and inspected named volumes.
- Compared named volumes and bind mounts.
- Configured persistent storage in Docker Compose.
- Tested data persistence across container removal and recreation.
- Troubleshot Docker networking and port conflicts.

### What I Can Do Now

I can configure Docker networking, connect application services using service names, choose appropriate storage types, and preserve application data independently of container lifecycles.

**Next: Day 20 — Docker Production Best Practices & Deployment.**
