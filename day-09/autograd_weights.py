import torch

x = torch.tensor(2.0)

weight = torch.tensor(3.0, requires_grad=True)
bias = torch.tensor(1.0, requires_grad=True)

prediction = x * weight + bias

loss = (prediction - 10) ** 2

loss.backward()

print("Prediction:", prediction.item())
print("Loss:", loss.item())
print("Weight gradient:", weight.grad.item())
print("Bias gradient:", bias.grad.item())