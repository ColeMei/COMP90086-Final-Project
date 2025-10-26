"""
Configuration classes for experiments.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any
import yaml


@dataclass
class DataConfig:
    """Data configuration."""
    type: str = 'original'  # 'original' or 'preprocessed'
    batch_size: int = 32
    val_split: float = 0.15
    num_workers: int = 4
    resize: Optional[tuple] = None  # (height, width) or None
    
    # Paths - support format strings with {split}
    rgb_dir: str = 'data/{split}/color'
    depth_dir: str = 'data/{split}/depth_raw'
    csv_path: str = 'data/nutrition5k_train.csv'
    mask_dir: Optional[str] = None
    
    # Preprocessing info (for tracking only)
    preprocessing_method: Optional[str] = None
    use_mask: bool = False
    
    # Data augmentation (ablation study control)
    enable_augmentation: bool = False
    aug_size: Optional[tuple] = (336, 448)  # (height, width) for augmentation resize
    aug_crop_size: Optional[tuple] = (320, 430)  # (height, width) for center crop
    aug_hflip_p: float = 0.5  # Horizontal flip probability
    aug_brightness: float = 0.1  # Brightness jitter range
    aug_contrast: float = 0.1  # Contrast jitter range
    aug_saturation: float = 0.05  # Saturation jitter range
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'DataConfig':
        return cls(**config_dict)


@dataclass
class ModelConfig:
    """Model configuration."""
    type: str = 'early_fusion'  # 'early_fusion', 'late_fusion', 'multiscale_fusion', 'volume_based'
    input_channels: int = 4
    dropout_rate: float = 0.3
    variant: str = 'baseline'  # 'baseline' or 'res_se_dilated'
    rgb_in_channels: int = 3
    depth_in_channels: int = 1
    
    # Multitask-specific parameter
    num_food_categories: int = 10  # Reserved for future use
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'ModelConfig':
        return cls(**config_dict)


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 50
    learning_rate: float = 0.001
    optimizer: str = 'adam'
    weight_decay: float = 0.0
    
    # Scheduler
    scheduler_type: Optional[str] = 'reduce_on_plateau'
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    
    # Early stopping
    early_stopping_patience: int = 10
    
    # Checkpointing
    save_frequency: int = 5  # Save every N epochs
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'TrainingConfig':
        return cls(**config_dict)


@dataclass
class ExperimentConfig:
    """
    Complete experiment configuration.
    """
    name: str
    description: str = ''
    
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    output_dir: str = 'results/experiments'
    seed: int = 42
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'ExperimentConfig':
        """Load experiment config from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            name=config_dict['name'],
            description=config_dict.get('description', ''),
            data=DataConfig.from_dict(config_dict.get('data', {})),
            model=ModelConfig.from_dict(config_dict.get('model', {})),
            training=TrainingConfig.from_dict(config_dict.get('training', {})),
            output_dir=config_dict.get('output_dir', 'results/experiments'),
            seed=config_dict.get('seed', 42)
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary (tuples converted to lists for YAML compatibility)."""
        def convert_tuples(obj):
            """Recursively convert tuples to lists for YAML serialization."""
            if isinstance(obj, tuple):
                return list(obj)
            elif isinstance(obj, dict):
                return {k: convert_tuples(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_tuples(item) for item in obj]
            return obj
        
        config_dict = {
            'name': self.name,
            'description': self.description,
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'output_dir': self.output_dir,
            'seed': self.seed
        }
        return convert_tuples(config_dict)
    
    def save(self, path: str):
        """Save config to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    def get_experiment_dir(self) -> Path:
        """Get experiment output directory."""
        return Path(self.output_dir) / self.name
