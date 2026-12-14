import numpy as np
import math

price_change = 2
volume_change = 4

price_weight = 0.5
volume_weight = 0.3
bias = 1

z = (price_change * price_weight) + (volume_change * volume_weight) + bias
hidden_output = max(0, z)

print(hidden_output)

weight_price_2 = 0.2
weight_volume_2 = 0.6
bias_2 = -1

z_2 = (price_change * weight_price_2) + (volume_change * weight_volume_2) + bias_2
hidden_output_2 = max(0, z_2)

print(round(hidden_output_2, 2))

weight_1 = 0.4
weight_2 = 0.7
output_bias = 0.5

z_out = (hidden_output * weight_1) + (hidden_output_2 * weight_2) + output_bias

sigmoid = 1 / (1 + math.exp(-z_out))
print(f"Sigmoid output: {sigmoid}")

# tanh_output = math.tanh(z)
# print(f"Tanh output: {tanh_output}")