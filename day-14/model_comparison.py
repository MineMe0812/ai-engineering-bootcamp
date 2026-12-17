import torch.nn as nn

from model import (
    build_model_a,
    build_model_b,
    build_model_c
)

models = {
    "Model A": build_model_a(),
    "Model B": build_model_b(),
    "Model C": build_model_c()
}

for model_name, model in models.items():
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    print(f"{model_name} Parameters")
    print(total_parameters)