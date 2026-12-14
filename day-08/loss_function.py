import math

actual = 1
prediction = 0.99

loss = -(
    actual * math.log(prediction)
    + (1 - actual) * math.log(1 - prediction)
)

print(f"Loss: {loss}")

