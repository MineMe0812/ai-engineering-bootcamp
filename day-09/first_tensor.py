import torch

# Create a scalar
scalar = torch.tensor(5)

# Create a vector
vector = torch.tensor([1, 2, 3])

# Create a matrix
matrix = torch.tensor([
    [1, 2],
    [3, 4]
])

print("Scalar:")
print(scalar)

print("Vector:")
print(vector)

print("Matrix:")
print(matrix)

print("Matrix shape:")
print(matrix.shape)
