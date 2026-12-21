from report_tasks import save_prediction_report

prediction = {
    "prediction": "UP",
    "confidence": 0.97
}

task = save_prediction_report.delay(prediction)

print("Task ID:", task.id)
print("Task submitted!")

result = task.get(timeout=15)

print("Task result:", result)