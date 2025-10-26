"""
Config-driven training script.

Usage:
    python scripts/train.py --config configs/experiments/baseline_original.yaml
    python scripts/train.py --config configs/experiments/baseline_depth_seg.yaml
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import numpy as np
from tqdm import tqdm
import time

from training.config import ExperimentConfig
from data.dataset import get_dataloaders
from models.early_fusion import EarlyFusionCNN
from models.late_fusion import LateFusionCNN
from models.multiscale_fusion import MultiScaleFusionCNN
from models.volume_based import VolumeBasedCalorieEstimator
from training.trainer import train_epoch as train_epoch_standard, validate as validate_standard
from utils.metrics import compute_all_metrics
from utils.logger import create_logger


def get_model(model_config):
    """Get model from config."""
    if model_config.type == 'early_fusion':
        return EarlyFusionCNN(
            input_channels=model_config.input_channels,
            dropout_rate=model_config.dropout_rate,
            variant=getattr(model_config, 'variant', 'baseline')
        )
    elif model_config.type == 'late_fusion':
        return LateFusionCNN(
            dropout_rate=model_config.dropout_rate,
            variant=getattr(model_config, 'variant', 'baseline'),
            rgb_in_channels=getattr(model_config, 'rgb_in_channels', 3),
            depth_in_channels=getattr(model_config, 'depth_in_channels', 1)
        )
    elif model_config.type == 'multiscale_fusion':
        return MultiScaleFusionCNN(
            rgb_in_channels=getattr(model_config, 'rgb_in_channels', 3),
            depth_in_channels=getattr(model_config, 'depth_in_channels', 1),
            dropout_rate=model_config.dropout_rate
        )
    elif model_config.type == 'volume_based':
        return VolumeBasedCalorieEstimator(
            dropout_rate=model_config.dropout_rate
        )
    else:
        raise ValueError(f"Unknown model type: {model_config.type}")


def get_optimizer(model, training_config):
    """Get optimizer from config."""
    if training_config.optimizer.lower() == 'adam':
        return optim.Adam(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay
        )
    elif training_config.optimizer.lower() == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unknown optimizer: {training_config.optimizer}")


def get_scheduler(optimizer, training_config):
    """Get learning rate scheduler from config."""
    if training_config.scheduler_type == 'reduce_on_plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=training_config.scheduler_patience,
            factor=training_config.scheduler_factor
        )
    elif training_config.scheduler_type is None:
        return None
    else:
        raise ValueError(f"Unknown scheduler: {training_config.scheduler_type}")


def main():
    parser = argparse.ArgumentParser(description='Train calorie estimation model')
    parser.add_argument('--config', type=str, required=True, help='Path to experiment config YAML')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    # Load config
    print(f"Loading config from: {args.config}")
    config = ExperimentConfig.from_yaml(args.config)

    print(f"\n{'='*60}")
    print(f"Experiment: {config.name}")
    print(f"Description: {config.description}")
    print(f"{'='*60}\n")

    # Create experiment directory
    exp_dir = config.get_experiment_dir()
    exp_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = exp_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)

    # Save config to experiment directory
    config.save(exp_dir / 'config.yaml')
    print(f"Experiment directory: {exp_dir}\n")

    # Initialize logger
    logger = create_logger(exp_dir, config.name)
    logger.info(f"Starting experiment: {config.name}")
    logger.info(f"Description: {config.description}")
    logger.log_config(config.to_dict())

    # Set random seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    logger.info(f"Random seed set to: {config.seed}")

    # Setup device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    logger.log_system_info(device)

    # Create data loaders
    logger.info("Loading data...")
    train_loader, val_loader = get_dataloaders(config.data, seed=config.seed)
    logger.log_dataset_info(len(train_loader.dataset), len(val_loader.dataset))

    # Create model
    logger.info("Creating model...")
    model = get_model(config.model).to(device)
    logger.log_model_info(model)
    
    # Setup training
    criterion = nn.MSELoss()
    optimizer = get_optimizer(model, config.training)
    scheduler = get_scheduler(optimizer, config.training)

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    start_time = time.time()

    logger.info(f"\nStarting training for {config.training.epochs} epochs...")

    try:
        for epoch in range(1, config.training.epochs + 1):
            epoch_start = time.time()

            # Train
            train_loss = train_epoch_standard(model, train_loader, optimizer, criterion, device)

            # Validate
            val_loss, predictions, targets = validate_standard(model, val_loader, criterion, device)

            # Calculate metrics
            metrics = compute_all_metrics(predictions, targets)

            # Get current learning rate
            current_lr = optimizer.param_groups[0]['lr']

            # Learning rate scheduling
            if scheduler is not None:
                scheduler.step(val_loss)

            # Check if best model
            is_best = val_loss < best_val_loss

            # Log epoch results
            epoch_time = time.time() - epoch_start
            logger.log_epoch(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                metrics=metrics,
                learning_rate=current_lr,
                epoch_time=epoch_time,
                is_best=is_best
            )

            # Save checkpoint
            if epoch % config.training.save_frequency == 0:
                checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'metrics': metrics,
                    'config': config.to_dict()
                }, checkpoint_path)
                logger.debug(f"Saved checkpoint: {checkpoint_path}")

            # Save best model
            if is_best:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_path = exp_dir / 'best_model.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': val_loss,
                    'metrics': metrics,
                    'config': config.to_dict()
                }, best_model_path)
            else:
                patience_counter += 1

            # Early stopping
            if patience_counter >= config.training.early_stopping_patience:
                logger.info(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # Training complete
        total_time = time.time() - start_time

        # Load best model for final evaluation
        best_checkpoint = torch.load(exp_dir / 'best_model.pt')
        final_metrics = best_checkpoint['metrics']

        logger.log_training_complete(total_time, final_metrics)

    except Exception as e:
        logger.log_error(e)
        raise


if __name__ == '__main__':
    main()
