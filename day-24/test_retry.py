from celery_app import unstable_task

task = unstable_task.delay()

print("Task ID:", task.id)
print("Task submitted!")

try:
    result = task.get(timeout=30)
    print("Result:", result)

except Exception as error:
    print("Final task failure:", error)