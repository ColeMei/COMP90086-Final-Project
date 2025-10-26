import numpy as np


def mean_squared_error(predictions, targets):
    """Calculate MSE."""
    return np.mean((predictions - targets) ** 2)


def mean_absolute_error(predictions, targets):
    """Calculate MAE."""
    return np.mean(np.abs(predictions - targets))


def root_mean_squared_error(predictions, targets):
    """Calculate RMSE."""
    return np.sqrt(mean_squared_error(predictions, targets))


def mean_absolute_percentage_error(predictions, targets, epsilon=1e-8):
    """Calculate MAPE (avoiding division by zero)."""
    return np.mean(np.abs((targets - predictions) / (targets + epsilon))) * 100


def r2_score(predictions, targets, epsilon: float = 1e-12):
    """Calculate R² score with safeguards.

    Handles constant targets (zero variance) by returning 1.0 if predictions
    match targets (within tolerance) and 0.0 otherwise, mirroring sklearn.
    """
    y_pred = np.asarray(predictions).reshape(-1)
    y_true = np.asarray(targets).reshape(-1)

    if y_true.size < 2:
        return 0.0

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot <= epsilon:
        return 1.0 if np.allclose(y_pred, y_true) else 0.0

    return 1 - (ss_res / ss_tot)


def compute_all_metrics(predictions, targets):
    """Compute all regression metrics."""
    metrics = {
        'MSE': mean_squared_error(predictions, targets),
        'RMSE': root_mean_squared_error(predictions, targets),
        'MAE': mean_absolute_error(predictions, targets),
        'MAPE': mean_absolute_percentage_error(predictions, targets),
        'R2': r2_score(predictions, targets)
    }
    return metrics


def print_metrics(metrics, prefix=''):
    """Pretty print metrics."""
    print(f'\n{prefix} Metrics:')
    print('-' * 40)
    for name, value in metrics.items():
        print(f'{name:8s}: {value:10.4f}')
    print('-' * 40)
