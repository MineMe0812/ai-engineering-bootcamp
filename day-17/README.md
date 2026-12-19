# Day 17 --- Docker Fundamentals for AI Engineers

## Learning objectives

Package the AI prediction API and its runtime dependencies into a Docker
image, then run it in a container.

## Lessons covered

1.  What Docker is.
2.  Docker images and containers.
3.  Writing a Dockerfile.
4.  Building a Docker image.
5.  Running FastAPI inside Docker.
6.  Mini-project: Containerize the AI API.

## Practical project

Copied the Day 16 API into the Day 17 project and prepared: -
`requirements.txt` with runtime dependencies. - `Dockerfile` based on
`python:3.10-slim`. - `.dockerignore` to exclude local development files
and `.env`. - Model checkpoint `best_model.pth`. - Fitted scaler
`scaler.pkl`.

Built the image:

``` bash
docker build -t crypto-trend-api .
```

Ran the container with environment variables and port mapping:

``` bash
docker run --rm --env-file .env -p 8000:8000 crypto-trend-api
```

Verified the FastAPI Swagger documentation at
`http://127.0.0.1:8000/docs` and successfully tested predictions from
inside the container.

## Important concepts

-   A Docker image is a packaged template; a container is an instance
    created from an image.
-   `FROM` selects the base image.
-   `WORKDIR` sets the working directory inside the image.
-   `COPY` copies files into the image.
-   `RUN` executes build-time commands such as installing dependencies.
-   `EXPOSE` documents the application port.
-   `CMD` defines the default startup command.
-   `-p 8000:8000` maps the host port to the container port.
-   `--env-file .env` passes environment variables at runtime; `.env`
    should not be baked into the image.
-   Keep required model assets in the build context so the application
    can load them.

## What I can do now

I can write a Dockerfile, build an image and run my FastAPI
model-serving application inside a container.
