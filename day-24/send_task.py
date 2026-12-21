from report_tasks import save_prediction_report

prediction = {
    "prediction_id": "prediction-001",
    "prediction": "UP",
    "confidence": 0.97
}

task1 = save_prediction_report.delay(prediction)
print(task1.get(timeout=10))

task2 = save_prediction_report.delay(prediction)
print(task2.get(timeout=10))