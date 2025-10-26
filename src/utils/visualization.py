import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history, save_path=None):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Dictionary with 'train_loss' and 'val_loss' lists
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Training Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Plot saved to {save_path}')
    
    plt.show()


def plot_predictions(predictions, targets, save_path=None):
    """
    Plot predicted vs actual calorie values.
    
    Args:
        predictions: Array of predicted values
        targets: Array of actual values
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    axes[0].scatter(targets, predictions, alpha=0.5, s=20)
    axes[0].plot([targets.min(), targets.max()], 
                 [targets.min(), targets.max()], 
                 'r--', linewidth=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Calories', fontsize=12)
    axes[0].set_ylabel('Predicted Calories', fontsize=12)
    axes[0].set_title('Predicted vs Actual', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Residual plot
    residuals = predictions - targets
    axes[1].scatter(targets, residuals, alpha=0.5, s=20)
    axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Actual Calories', fontsize=12)
    axes[1].set_ylabel('Residual (Predicted - Actual)', fontsize=12)
    axes[1].set_title('Residual Plot', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Plot saved to {save_path}')
    
    plt.show()


def plot_sample_images(dataset, indices, save_path=None):
    """
    Visualize sample RGB and depth images with calorie labels.
    
    Args:
        dataset: CalorieDataset instance
        indices: List of indices to visualize
        save_path: Path to save figure (optional)
    """
    n_samples = len(indices)
    fig, axes = plt.subplots(2, n_samples, figsize=(4*n_samples, 8))
    
    if n_samples == 1:
        axes = axes.reshape(-1, 1)
    
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        rgb = sample['rgb'].permute(1, 2, 0).numpy()  # CHW -> HWC
        depth = sample['depth'].squeeze().numpy()  # Remove channel dim
        calorie = sample['calorie'].item()
        dish_id = sample['dish_id']
        
        # RGB image
        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f'{dish_id}\nCalories: {calorie:.1f}', fontsize=10)
        axes[0, i].axis('off')
        
        # Depth image
        axes[1, i].imshow(depth, cmap='viridis')
        axes[1, i].set_title('Depth Map', fontsize=10)
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Plot saved to {save_path}')
    
    plt.show()


def plot_calorie_distribution(calories, save_path=None):
    """
    Plot histogram of calorie distribution.
    
    Args:
        calories: Array of calorie values
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 6))
    plt.hist(calories, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Calories', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Calorie Values', fontsize=14)
    plt.axvline(np.mean(calories), color='r', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(calories):.1f}')
    plt.axvline(np.median(calories), color='g', linestyle='--', 
                linewidth=2, label=f'Median: {np.median(calories):.1f}')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Plot saved to {save_path}')
    
    plt.show()
