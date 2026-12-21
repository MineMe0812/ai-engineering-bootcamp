import redis

# Connect to Redis
client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)

# Test connection
print("Redis connected:", client.ping())

# Store data
client.set("student", "AI Engineer")

# Retrieve data
student = client.get("student")

print("Student:", student)