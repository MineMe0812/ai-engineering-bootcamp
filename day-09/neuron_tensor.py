import torch

inputs = torch.tensor([2.0, 4.0])

weights = torch.tensor([0.5, 0.3])

bias = torch.tensor(1.0)

z = torch.dot(inputs, weights) + bias

print("Neuron output:", z)