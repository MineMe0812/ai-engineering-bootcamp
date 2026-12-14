prediction = 0.8
actual = 1.0

loss = (prediction - actual) ** 2

gradient = 2 * (prediction - actual)

print("Loss:", loss)
print("Gradient:", gradient)

input_value = 2.0
weight = 0.5
bias = 0.0

prediction = input_value * weight + bias

print("prediction:", prediction)

weight = 0.5
learning_rate = 0.1
weight_gradient = 0.8

weight_new = weight - (learning_rate * weight_gradient)
print("new weight:", weight_new)