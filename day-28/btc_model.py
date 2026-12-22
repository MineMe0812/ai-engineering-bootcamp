import torch
import torch.nn as nn


class BTCClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    torch.manual_seed(42)

    model = BTCClassifier()

    sample = torch.randn(10, 5)
    output = model(sample)

    print("Model:")
    print(model)

    print("\nOutput shape:")
    print(output.shape)

    print("\nSample predictions:")
    print(torch.argmax(output, dim=1))