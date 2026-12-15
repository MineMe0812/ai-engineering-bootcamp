import torch
import torch.nn as nn

# Raw model outputs (logits)
logits = torch.tensor([
    [2.0, 1.0, 0.1]
])

# Correct category: UP = class 0
target = torch.tensor([1])

criterion = nn.CrossEntropyLoss()

loss = criterion(logits, target)

print("Loss:", loss.item())