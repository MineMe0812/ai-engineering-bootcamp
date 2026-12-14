import numpy as np

prices = np.array([
    [90000, 3000, 150],
    [95000, 3200, 160],
    [92000, 3100, 155]
])

print(prices.max(axis=0))
print(prices.min(axis=0))
print(prices.mean(axis=1))