import torch

inputs = torch.tensor([2.0, 4.0])

weights = torch.tensor([
    [0.5, 0.3],
    [0.2, 0.6],
    [0.4, 0.1]
])

bias = torch.tensor([1.0, -1.0, 0.5])

outputs = weights @ inputs + bias

print("Layer outputs:", outputs)

