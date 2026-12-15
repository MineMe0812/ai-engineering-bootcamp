import torch
import torch.nn as nn

X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]])

model = nn.Linear(1, 1)

predictions = model(X)

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

for epoch in range(1000):
    predictions = model(X)

    loss = loss_function(predictions, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    # if (epoch + 1) % 10 == 0:
    #     print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")
        
test_input = torch.tensor([[6.0], [7.0], [8.0]])

with torch.no_grad():
    test_predictions = model(test_input)

print("Test inputs:", test_input)
print("Predictions:", test_predictions)
print("Learned weight:", model.weight.item())
print("Learned bias:", model.bias.item())