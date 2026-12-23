import numpy as np

data = np.load("data/btc_1m_pattern_dataset.npz")

print("Dataset contents")
print("=" * 50)

for key in data.files:
    values = data[key]

    print(f"\n{key}")
    print("Shape:", values.shape)
    print("Data type:", values.dtype)

    if key == "timestamps":
        print("First:", values[0])
        print("Last:", values[-1])