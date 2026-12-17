import csv

def save_experiment_results(results):
    with open("experiment_results.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "learning_rate",
                "batch_size",
                "best_epoch",
                "training_loss",
                "validation_loss",
                "validation_accuracy"
            ]
        )

        writer.writeheader()
        
        for result in results:
            writer.writerow({
                "model": result["model"],
                "learning_rate": result["learning_rate"],
                "batch_size": result["batch_size"],
                "best_epoch": result["best_epoch"],
                "training_loss": result["training_loss"],
                "validation_loss": result["validation_loss"],
                "validation_accuracy": result["validation_accuracy"]
            })