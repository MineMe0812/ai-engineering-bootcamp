import torch.nn as nn
import torch

model = nn.Sequential(
    nn.Linear(5, 64),
    nn.ReLU(),

    nn.Linear(64, 32),
    nn.ReLU(),

    nn.Linear(32, 3)
)

test_input = torch.randn(1, 5)
output = model(test_input)

predicted_class = torch.argmax(output, dim=1)