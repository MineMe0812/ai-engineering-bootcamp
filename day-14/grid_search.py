learning_rates = [0.001, 0.01, 0.05]
batch_sizes = [32, 64, 128]

total_experiments = 0

experiments = []

for learning_rate in learning_rates:
    for batch_size in batch_sizes:
        total_experiments += 1
        experiments.append({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "validation_accuracy": None
        })
      

print(f"Total experiments: {total_experiments}")
print(experiments[0])
print(experiments[-1])