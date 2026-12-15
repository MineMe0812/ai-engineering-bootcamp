import torch

a = torch.tensor([100., 200., 300., 400.])

print(a + 50)
print(a * 2)
print(a.mean())
print(a.max())
print(a.min())
print(a[a > 200])