import torch

x = torch.tensor(5.0, requires_grad=True)

y = x ** 2

y.backward()

print("Value of x:", x.item())
print("Value of y:", y.item())
print("Gradient:", x.grad.item())