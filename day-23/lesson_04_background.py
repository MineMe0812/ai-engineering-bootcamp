from fastapi import FastAPI, BackgroundTasks
import uvicorn
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()


def save_report(message):
    try:
        with open("reports.txt", "a") as file:
            file.write(message + "\n")

        logger.info("Report saved successfully")

    except Exception:
        logger.exception("Failed to save report")


@app.post("/report")
def create_report(background_tasks: BackgroundTasks):
    background_tasks.add_task(
        save_report,
        "Crypto prediction report created"
    )

    return {
        "message": "Report request accepted"
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)