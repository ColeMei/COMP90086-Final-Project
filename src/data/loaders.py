"""
Image loaders for different data sources.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from PIL import Image
import numpy as np
from typing import Tuple


class ImageLoader(ABC):
    """Abstract base class for image loaders."""
    
    @abstractmethod
    def load_rgb(self, identifier: str, rgb_dir: Path) -> Image.Image:
        """Load RGB image."""
        pass
    
    @abstractmethod
    def load_depth(self, identifier: str, depth_dir: Path) -> Image.Image:
        """Load depth image."""
        pass
    
    @abstractmethod
    def get_identifiers(self, rgb_dir: Path) -> list:
        """Get list of all sample identifiers."""
        pass


class OriginalImageLoader(ImageLoader):
    """
    Loader for original data structure:
    data/{split}/color/{dish_id}/rgb.png
    data/{split}/depth_raw/{dish_id}/depth_raw.png
    """
    
    def load_rgb(self, identifier: str, rgb_dir: Path) -> Image.Image:
        rgb_path = rgb_dir / identifier / 'rgb.png'
        return Image.open(rgb_path).convert('RGB')
    
    def load_depth(self, identifier: str, depth_dir: Path) -> Image.Image:
        depth_path = depth_dir / identifier / 'depth_raw.png'
        return Image.open(depth_path)
    
    def get_identifiers(self, rgb_dir: Path) -> list:
        return sorted([d.name for d in rgb_dir.iterdir() if d.is_dir()])
    
    def validate_sample(self, identifier: str, rgb_dir: Path, depth_dir: Path) -> bool:
        """Check if sample files exist and are valid."""
        rgb_path = rgb_dir / identifier / 'rgb.png'
        depth_path = depth_dir / identifier / 'depth_raw.png'
        
        if not rgb_path.exists() or not depth_path.exists():
            return False
        
        try:
            with Image.open(rgb_path) as img:
                img.verify()
            with Image.open(depth_path) as img:
                img.verify()
            return True
        except:
            return False


class PreprocessedImageLoader(ImageLoader):
    """
    Loader for preprocessed (segmented) data:
    results/preprocessing/{method}/{split}/{split}_dish_{id}_food_only.png
    results/preprocessing/{method}/{split}/{split}_dish_{id}_food_only_depth.png
    
    Note: Both RGB and depth must be masked for consistent multi-modal training.
    """
    
    def load_rgb(self, identifier: str, rgb_dir: Path) -> Image.Image:
        # Identifier format: train_dish_0001 or test_dish_3301
        rgb_path = rgb_dir / f'{identifier}_food_only.png'
        if not rgb_path.exists():
            # Fallback: try without _food_only suffix
            rgb_path = rgb_dir / f'{identifier}.png'
        return Image.open(rgb_path).convert('RGB')
    
    def load_depth(self, identifier: str, depth_dir: Path) -> Image.Image:
        # Try masked depth first (new behavior - critical for consistent multi-modal input)
        depth_path = depth_dir / f'{identifier}_food_only_depth.png'
        if not depth_path.exists():
            # Fallback to original unmasked depth (backward compatibility)
            depth_path = depth_dir / f'{identifier}_depth.png'
        return Image.open(depth_path)
    
    def get_identifiers(self, rgb_dir: Path) -> list:
        # Extract identifiers from RGB files only (not depth files)
        identifiers = []
        for file in sorted(rgb_dir.glob('*_food_only.png')):
            # Remove _food_only suffix to get identifier
            name = file.stem[:-10]  # Remove _food_only
            identifiers.append(name)
        return sorted(set(identifiers))
    
    def validate_sample(self, identifier: str, rgb_dir: Path, depth_dir: Path) -> bool:
        """Check if sample files exist and are valid."""
        rgb_path = rgb_dir / f'{identifier}_food_only.png'
        if not rgb_path.exists():
            rgb_path = rgb_dir / f'{identifier}.png'
        
        # Try masked depth first, fallback to original
        depth_path = depth_dir / f'{identifier}_food_only_depth.png'
        if not depth_path.exists():
            depth_path = depth_dir / f'{identifier}_depth.png'
        
        if not rgb_path.exists() or not depth_path.exists():
            return False
        
        try:
            with Image.open(rgb_path) as img:
                img.verify()
            with Image.open(depth_path) as img:
                img.verify()
            return True
        except:
            return False


def get_loader(data_type: str) -> ImageLoader:
    """Factory function to get appropriate loader."""
    if data_type == 'original':
        return OriginalImageLoader()
    elif data_type == 'preprocessed':
        return PreprocessedImageLoader()
    else:
        raise ValueError(f"Unknown data type: {data_type}")
