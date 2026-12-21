from celery_app import add_numbers

task = add_numbers.delay(10, 20)

print("Task ID:", task.id)
print("Task submitted!")

# Wait for the result
result = task.get(timeout=10)

print("Task result:", result)