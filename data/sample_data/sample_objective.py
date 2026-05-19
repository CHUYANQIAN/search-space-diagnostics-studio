import math


def objective(params):
    learning_rate = params["learning_rate"]
    batch_size = params["batch_size"]
    depth = params["depth"]
    augmentation_strength = params.get("augmentation_strength", 0.5)
    dropout = params.get("dropout", 0.2)

    log_lr = math.log10(learning_rate)
    lr_term = -0.45 * (log_lr + 3.0) ** 2
    depth_term = -0.025 * (depth - 4) ** 2
    dropout_term = -0.30 * (dropout - 0.2) ** 2
    augmentation_term = -0.12 * (augmentation_strength - 0.45) ** 2
    interaction = 0.09 if learning_rate < 0.003 and 0.35 <= augmentation_strength <= 0.65 else 0.0
    batch_term = {16: -0.01, 32: 0.015, 64: 0.0}.get(batch_size, -0.01)
    return 0.82 + lr_term + depth_term + dropout_term + augmentation_term + interaction + batch_term

