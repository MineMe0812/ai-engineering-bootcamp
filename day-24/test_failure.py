import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "day-19"))

from celery_app import failing_task

task = failing_task.delay()

try:
    print(task.get(timeout=20))
except Exception as error:
    print("Task failed:", error)
    print("Task ID:", task.id)
    print("Task state:", task.state)