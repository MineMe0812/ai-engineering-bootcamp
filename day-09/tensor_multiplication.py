import torch

a = torch.tensor([
    [2, 3],
    [4, 5]
])

b = torch.tensor([
    [1, 2],
    [3, 4]
])

print("Element-wise multiplication:")
print(a * b)

print("Matrix multiplication:")
print(a @ b)