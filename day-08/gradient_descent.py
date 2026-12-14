weight = 0.4
learning_rate = 0.1
gradient = 0.5

weight_new = weight - (learning_rate * gradient)

print(f"Updated weight: {round(weight_new, 2)}")