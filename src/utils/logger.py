"""
Enhanced logging utilities for HPC training.
Provides detailed logging for experiment tracking and report writing.
"""

import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import torch


class ExperimentLogger:
    """
    Comprehensive logger for experiment tracking.
    Logs to both file and console, saves metrics in JSON format.
    """
    
    def __init__(self, exp_dir: Path, exp_name: str, console_level=logging.INFO):
        """
        Initialize experiment logger.
        
        Args:
            exp_dir: Experiment directory path
            exp_name: Experiment name
            console_level: Logging level for console output
        """
        self.exp_dir = Path(exp_dir)
        self.exp_name = exp_name
        self.log_dir = self.exp_dir / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create logger
        self.logger = logging.getLogger(exp_name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []  # Clear existing handlers
        
        # File handler (detailed logs)
        log_file = self.log_dir / f'{exp_name}.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
        
        # Console handler (important messages only)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_level)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # Metrics storage
        self.metrics_file = self.exp_dir / 'metrics.json'
        self.metrics = {
            'experiment_name': exp_name,
            'start_time': datetime.now().isoformat(),
            'epochs': [],
            'best_epoch': None,
            'best_val_loss': float('inf'),
            'final_metrics': {},
            'system_info': {}
        }
        
        self.info(f"Experiment logger initialized: {exp_name}")
        self.info(f"Log directory: {self.log_dir}")
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def debug(self, message: str):
        """Log debug message."""
        self.logger.debug(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)
    
    def log_system_info(self, device: torch.device):
        """Log system and environment information."""
        system_info = {
            'device': str(device),
            'cuda_available': torch.cuda.is_available(),
            'pytorch_version': torch.__version__,
        }
        
        if torch.cuda.is_available():
            try:
                cudnn_ver = torch.backends.cudnn.version()
            except:
                cudnn_ver = "bundled"

            system_info.update({
                'cuda_version': torch.version.cuda,
                'cudnn_version': cudnn_ver,
                'gpu_count': torch.cuda.device_count(),
                'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else None,
                'gpu_memory_total': f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB" if torch.cuda.device_count() > 0 else None,
            })
        
        self.metrics['system_info'] = system_info
        
        self.info("=" * 60)
        self.info("System Information:")
        for key, value in system_info.items():
            self.info(f"  {key}: {value}")
        self.info("=" * 60)
    
    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration."""
        self.metrics['config'] = config
        
        self.info("\nExperiment Configuration:")
        self.info(json.dumps(config, indent=2))
    
    def log_model_info(self, model: torch.nn.Module):
        """Log model architecture information."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        model_info = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),  # Assuming float32
        }
        
        self.metrics['model_info'] = model_info
        
        self.info("\nModel Information:")
        self.info(f"  Total parameters: {total_params:,}")
        self.info(f"  Trainable parameters: {trainable_params:,}")
        self.info(f"  Model size: {model_info['model_size_mb']:.2f} MB")
    
    def log_dataset_info(self, train_size: int, val_size: int, test_size: Optional[int] = None):
        """Log dataset split information."""
        dataset_info = {
            'train_samples': train_size,
            'val_samples': val_size,
        }
        if test_size is not None:
            dataset_info['test_samples'] = test_size
        
        self.metrics['dataset_info'] = dataset_info
        
        self.info("\nDataset Information:")
        self.info(f"  Train samples: {train_size}")
        self.info(f"  Validation samples: {val_size}")
        if test_size is not None:
            self.info(f"  Test samples: {test_size}")
    
    def log_epoch(self, epoch: int, train_loss: float, val_loss: float, 
                  metrics: Dict[str, float], learning_rate: float, 
                  epoch_time: float, is_best: bool = False):
        """
        Log epoch results.
        
        Args:
            epoch: Epoch number
            train_loss: Training loss
            val_loss: Validation loss
            metrics: Dictionary of validation metrics (MAE, RMSE, etc.)
            learning_rate: Current learning rate
            epoch_time: Time taken for epoch (seconds)
            is_best: Whether this is the best epoch so far
        """
        epoch_data = {
            'epoch': epoch,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'learning_rate': float(learning_rate),
            'epoch_time': float(epoch_time),
            'is_best': is_best,
            **{k: float(v) for k, v in metrics.items()}
        }
        
        self.metrics['epochs'].append(epoch_data)
        
        # Update best metrics
        if is_best:
            self.metrics['best_epoch'] = epoch
            self.metrics['best_val_loss'] = float(val_loss)
            self.metrics['best_metrics'] = {k: float(v) for k, v in metrics.items()}
        
        # Log to console/file
        self.info(f"\nEpoch {epoch}:")
        self.info(f"  Train Loss: {train_loss:.4f}")
        self.info(f"  Val Loss: {val_loss:.4f}")
        for metric_name, metric_value in metrics.items():
            self.info(f"  {metric_name}: {metric_value:.4f}")
        self.info(f"  Learning Rate: {learning_rate:.6f}")
        self.info(f"  Time: {epoch_time:.2f}s")
        if is_best:
            self.info("  ✓ New best model!")
        
        # Save metrics after each epoch
        self.save_metrics()
    
    def log_training_complete(self, total_time: float, final_metrics: Dict[str, float]):
        """Log training completion summary."""
        self.metrics['end_time'] = datetime.now().isoformat()
        self.metrics['total_training_time'] = float(total_time)
        self.metrics['final_metrics'] = {k: float(v) for k, v in final_metrics.items()}
        
        self.info("\n" + "=" * 60)
        self.info("Training Complete!")
        self.info("=" * 60)
        self.info(f"Total time: {total_time / 60:.2f} minutes")
        self.info(f"Best epoch: {self.metrics['best_epoch']}")
        self.info(f"Best val loss: {self.metrics['best_val_loss']:.4f}")
        if 'best_metrics' in self.metrics:
            self.info("Best metrics:")
            for metric_name, metric_value in self.metrics['best_metrics'].items():
                self.info(f"  {metric_name}: {metric_value:.4f}")
        self.info("=" * 60)
        
        self.save_metrics()
    
    def save_metrics(self):
        """Save metrics to JSON file."""
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def log_error(self, error: Exception):
        """Log error information."""
        self.error(f"Error occurred: {type(error).__name__}: {str(error)}")
        self.metrics['error'] = {
            'type': type(error).__name__,
            'message': str(error),
            'timestamp': datetime.now().isoformat()
        }
        self.save_metrics()


def create_logger(exp_dir: Path, exp_name: str) -> ExperimentLogger:
    """
    Factory function to create experiment logger.
    
    Args:
        exp_dir: Experiment directory
        exp_name: Experiment name
    
    Returns:
        ExperimentLogger instance
    """
    return ExperimentLogger(exp_dir, exp_name)

