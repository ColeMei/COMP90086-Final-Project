"""
Prediction script for calorie estimation models.
Generates submission files from trained experiment models.

Usage:
    python scripts/predict.py --experiment exp001_early_fusion_original
    python scripts/predict.py --all  # Generate predictions for all experiments
"""

import os
import sys
import yaml
import torch
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.models.early_fusion import EarlyFusionCNN
from src.models.late_fusion import LateFusionCNN
from src.models.multiscale_fusion import MultiScaleFusionCNN
from src.models.volume_based import VolumeBasedCalorieEstimator
from src.data.dataset import FlexibleCalorieDataset
from src.training.config import DataConfig


def load_model(config_dict, checkpoint_path, device):
    """
    Load model from checkpoint based on config.
    Supports: early_fusion, late_fusion, multiscale_fusion, volume_based

    Args:
        config_dict: Configuration dictionary
        checkpoint_path: Path to model checkpoint
        device: Device to load model on

    Returns:
        Loaded model
    """
    model_type = config_dict['model']['type']

    if model_type == 'early_fusion':
        model = EarlyFusionCNN(
            input_channels=config_dict['model'].get('input_channels', 4),
            dropout_rate=config_dict['model'].get('dropout_rate', 0.3),
            variant=config_dict['model'].get('variant', 'baseline')
        )
    elif model_type == 'late_fusion':
        model = LateFusionCNN(
            dropout_rate=config_dict['model'].get('dropout_rate', 0.3),
            variant=config_dict['model'].get('variant', 'baseline'),
            rgb_in_channels=config_dict['model'].get('rgb_in_channels', 3),
            depth_in_channels=config_dict['model'].get('depth_in_channels', 1)
        )
    elif model_type == 'multiscale_fusion':
        model = MultiScaleFusionCNN(
            rgb_in_channels=config_dict['model'].get('rgb_in_channels', 3),
            depth_in_channels=config_dict['model'].get('depth_in_channels', 1),
            dropout_rate=config_dict['model'].get('dropout_rate', 0.5)
        )
    elif model_type == 'volume_based':
        model = VolumeBasedCalorieEstimator(
            dropout_rate=config_dict['model'].get('dropout_rate', 0.5)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported: early_fusion, late_fusion, multiscale_fusion, volume_based")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle both direct state dict and wrapped checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model


def predict(model, test_loader, device):
    """
    Run predictions on test set.
    
    Args:
        model: Trained model
        test_loader: DataLoader for test data
        device: Device to run inference on
    
    Returns:
        predictions: Dict mapping sample_id to predicted calorie value
    """
    model.eval()
    predictions = {}
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Generating predictions"):
            rgb = batch['rgb'].to(device)
            depth = batch['depth'].to(device)
            mask = batch.get('mask')
            if mask is not None:
                mask = mask.to(device)
            sample_ids = batch['id']
            
            # Get predictions
            outputs = model(rgb, depth, mask)
            
            # Store predictions - extract dish ID from identifier
            for sample_id, pred in zip(sample_ids, outputs.cpu().numpy()):
                # Convert test_dish_3301 -> dish_3301
                dish_id = '_'.join(sample_id.split('_')[-2:])
                if not dish_id.startswith('dish_'):
                    dish_id = f'dish_{dish_id}'
                predictions[dish_id] = float(pred)
    
    return predictions


def save_predictions(predictions, output_path, sample_submission_path):
    """
    Save predictions in submission format.
    
    Args:
        predictions: Dict mapping dish_id to predicted value
        output_path: Path to save predictions CSV
        sample_submission_path: Path to sample submission CSV (for format reference)
    """
    # Create submission dataframe from all predictions (sorted by ID)
    sorted_ids = sorted(predictions.keys())
    submission_df = pd.DataFrame({
        'ID': sorted_ids,
        'Value': [predictions[dish_id] for dish_id in sorted_ids]
    })
    
    # Save to CSV
    submission_df.to_csv(output_path, index=False)
    print(f"✅ Saved predictions to {output_path}")
    print(f"   Total predictions: {len(submission_df)}")
    print(f"   Prediction range: [{submission_df['Value'].min():.2f}, {submission_df['Value'].max():.2f}]")
    print(f"   Mean prediction: {submission_df['Value'].mean():.2f}")


def predict_experiment(experiment_name, project_root):
    """
    Generate predictions for a single experiment.
    
    Args:
        experiment_name: Name of experiment (e.g., 'exp001_early_fusion_original')
        project_root: Path to project root directory
    """
    print("\n" + "="*70)
    print(f"Generating predictions for: {experiment_name}")
    print("="*70)
    
    # Paths
    exp_dir = project_root / 'results' / 'experiments' / experiment_name
    config_path = exp_dir / 'config.yaml'
    checkpoint_path = exp_dir / 'best_model.pt'
    submission_dir = project_root / 'data' / 'submission'
    sample_submission = project_root / 'data' / 'sample_submission.csv'
    output_path = submission_dir / f'{experiment_name}_submission.csv'
    
    # Check if checkpoint exists
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print(f"   Skipping {experiment_name}")
        return False
    
    # Check if config exists
    if not config_path.exists():
        print(f"❌ Config not found: {config_path}")
        print(f"   Skipping {experiment_name}")
        return False
    
    # Load config (with fallback for tuple tags)
    try:
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
    except yaml.constructor.ConstructorError:
        # Fallback: use unsafe load for configs with Python tuple tags
        print(f"⚠️  {experiment_name}: Config has Python tuples, using unsafe load...")
        with open(config_path, 'r') as f:
            config_dict = yaml.unsafe_load(f)
    
    print(f"\nModel type: {config_dict['model']['type']}")
    print(f"Data type: {config_dict['data']['type']}")
    print(f"Checkpoint: {checkpoint_path}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create DataConfig for test set
    data_config = DataConfig(**config_dict['data'])
    
    # Create test dataset
    print("\nLoading test dataset...")
    test_dataset = FlexibleCalorieDataset(
        config=data_config,
        split='test',
        validate_images=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"Test set size: {len(test_dataset)}")
    
    # Load model
    print("\nLoading model...")
    model = load_model(config_dict, checkpoint_path, device)
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Generate predictions
    print("\nGenerating predictions...")
    predictions = predict(model, test_loader, device)
    
    # Save predictions
    submission_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(predictions, output_path, sample_submission)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Generate predictions for trained models')
    parser.add_argument('--experiment', type=str, help='Experiment name (e.g., exp001_baseline_early)')
    parser.add_argument('--experiment-dir', type=str, help='Experiment directory path')
    parser.add_argument('--output-dir', type=str, help='Output directory for predictions')
    parser.add_argument('--all', action='store_true', help='Generate predictions for all experiments')
    args = parser.parse_args()

    # Get project root
    project_root = Path(__file__).parent.parent

    # Handle --experiment-dir argument (for HPC)
    if args.experiment_dir:
        exp_dir = Path(args.experiment_dir)
        output_dir = Path(args.output_dir) if args.output_dir else project_root / 'results' / 'predictions' / exp_dir.name

        config_path = exp_dir / 'config.yaml'
        checkpoint_path = exp_dir / 'best_model.pt'

        if not checkpoint_path.exists():
            print(f"❌ Model not found: {checkpoint_path}")
            return

        # Load config (with fallback for tuple tags)
        try:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
        except yaml.constructor.ConstructorError:
            # Fallback: use unsafe load for configs with Python tuple tags
            print("⚠️  Config has Python tuples, using unsafe load...")
            with open(config_path, 'r') as f:
                config_dict = yaml.unsafe_load(f)

        # Device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")

        # Create test dataset
        data_config = DataConfig(**config_dict['data'])
        test_dataset = FlexibleCalorieDataset(config=data_config, split='test', validate_images=True)
        test_loader = DataLoader(test_dataset, batch_size=data_config.batch_size, shuffle=False,
                                num_workers=data_config.num_workers, pin_memory=torch.cuda.is_available())

        # Load model and predict
        model = load_model(config_dict, checkpoint_path, device)
        predictions = predict(model, test_loader, device)

        # Save
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / 'predictions.csv'
        save_predictions(predictions, output_path, None)
        return

    # Get list of experiments
    experiments_dir = project_root / 'results' / 'experiments'

    if args.all:
        # Find all experiments with checkpoints
        experiments = []
        for exp_dir in sorted(experiments_dir.iterdir()):
            if exp_dir.is_dir() and (exp_dir / 'best_model.pt').exists():
                experiments.append(exp_dir.name)
        
        if not experiments:
            print("❌ No experiments with checkpoints found")
            return
        
        print(f"Found {len(experiments)} experiments with checkpoints:")
        for exp in experiments:
            print(f"  - {exp}")
        
        # Generate predictions for all
        successful = []
        failed = []
        for exp_name in experiments:
            if predict_experiment(exp_name, project_root):
                successful.append(exp_name)
            else:
                failed.append(exp_name)
        
        # Summary
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"✅ Successful: {len(successful)}/{len(experiments)}")
        for exp in successful:
            print(f"   - {exp}")
        if failed:
            print(f"\n❌ Failed: {len(failed)}/{len(experiments)}")
            for exp in failed:
                print(f"   - {exp}")
        
        print(f"\nSubmission files saved to: {project_root / 'data' / 'submission'}")
    
    elif args.experiment:
        # Generate predictions for single experiment
        predict_experiment(args.experiment, project_root)
    
    else:
        print("❌ Please specify --experiment <name> or --all")
        parser.print_help()


if __name__ == '__main__':
    main()
