import torch
import torch.nn as nn

# Neural network with:
# 2 input features
# 3 hidden neurons
# 1 output neuron

model = nn.Sequential(
    nn.Linear(2, 3),
    nn.ReLU(),
    nn.Linear(3, 1),
    nn.Sigmoid()
)

inputs = torch.tensor([[2.0, 4.0]])

prediction = model(inputs)

print("Prediction:", prediction)
print("Output shape:", prediction.shape)