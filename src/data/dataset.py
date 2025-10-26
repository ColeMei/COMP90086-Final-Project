"""
Flexible dataset implementation that supports different data sources.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import Optional, Tuple, List

from .loaders import get_loader
from .transforms import RGBDepthTransform, NoTransform
from training.config import DataConfig


class FlexibleCalorieDataset(Dataset):
    """
    Flexible dataset for calorie estimation from RGB and depth images.
    Supports both original and preprocessed data via configuration.
    
    Args:
        config: DataConfig object specifying data source and parameters
        split: 'train' or 'test'
        transform: Optional transform to apply to images
        validate_images: Whether to validate images during initialization
    """
    
    def __init__(
        self,
        config: DataConfig,
        split: str = 'train',
        transform=None,
        validate_images: bool = True
    ):
        self.config = config
        self.split = split
        self.transform = transform
        self.use_mask = bool(config.use_mask)
        
        # Setup augmentation transforms for RGB-D pairs
        if config.enable_augmentation:
            if split == 'train':
                # Training: full augmentation
                self.rgbd_transform = RGBDepthTransform(
                    size=config.aug_size,
                    crop_size=config.aug_crop_size,
                    hflip_p=config.aug_hflip_p,
                    brightness=config.aug_brightness,
                    contrast=config.aug_contrast,
                    saturation=config.aug_saturation,
                    is_training=True
                )
            else:
                # Validation/test: geometric only (no flip/jitter)
                self.rgbd_transform = RGBDepthTransform(
                    size=config.aug_size,
                    crop_size=config.aug_crop_size,
                    hflip_p=0.0,
                    brightness=0.0,
                    contrast=0.0,
                    saturation=0.0,
                    is_training=False
                )
        else:
            # No augmentation (ablation baseline)
            self.rgbd_transform = None
        if config.mask_dir:
            formatted = config.mask_dir.format(split=split)
            self.mask_dir = Path(formatted)
        else:
            self.mask_dir = None
        self._mask_dir_checked = False
        self._mask_missing_logged = False
        
        # Resolve paths with split placeholder
        self.rgb_dir = Path(config.rgb_dir.format(split=split))
        self.depth_dir = Path(config.depth_dir.format(split=split))
        
        # Get appropriate loader based on data type
        self.loader = get_loader(config.type)
        
        # Get list of sample identifiers
        all_identifiers = self.loader.get_identifiers(self.rgb_dir)
        
        # Load calorie labels if available (train only)
        self.labels = None
        if split == 'train' and config.csv_path and os.path.exists(config.csv_path):
            df = pd.read_csv(config.csv_path)
            self.labels = dict(zip(df['ID'], df['Value']))
        
        # Validate images and filter corrupted ones
        if validate_images:
            print(f"Validating {len(all_identifiers)} images...")
            valid_identifiers = []
            corrupted_count = 0
            
            for i, identifier in enumerate(all_identifiers):
                if (i + 1) % 500 == 0:
                    print(f"  Validated {i + 1}/{len(all_identifiers)}...")
                
                if self.loader.validate_sample(identifier, self.rgb_dir, self.depth_dir):
                    valid_identifiers.append(identifier)
                else:
                    corrupted_count += 1
            
            self.identifiers = valid_identifiers
            
            if corrupted_count > 0:
                print(f"⚠️  Filtered out {corrupted_count} corrupted/missing images")
            print(f"✅ Using {len(self.identifiers)} valid images")
        else:
            self.identifiers = all_identifiers
    
    def __len__(self):
        return len(self.identifiers)
    
    def __getitem__(self, idx):
        identifier = self.identifiers[idx]
        
        # Load RGB image
        rgb_img = self.loader.load_rgb(identifier, self.rgb_dir)
        
        # Load depth image
        depth_img = self.loader.load_depth(identifier, self.depth_dir)
        
        # Apply augmentation pipeline if enabled
        mask_tensor = None
        if self.rgbd_transform is not None:
            # Load mask if requested (before augmentation)
            mask_img = None
            if self.use_mask:
                mask_array = self._load_mask_array(identifier, target_size=rgb_img.size)
                # Convert to PIL Image for augmentation
                mask_img = Image.fromarray((mask_array * 255).astype('uint8'), mode='L')
            
            # Apply augmentation (handles RGB, depth, and optionally mask)
            if mask_img is not None:
                rgb_tensor, depth_tensor, mask_tensor = self.rgbd_transform(rgb_img, depth_img, mask_img)
                mask_tensor = mask_tensor / 255.0  # Normalize back to [0, 1]
            else:
                rgb_tensor, depth_tensor = self.rgbd_transform(rgb_img, depth_img)
            
            # Normalize depth from 16-bit to [0, 1]
            depth_tensor = depth_tensor / 65535.0
        else:
            # Legacy path: manual resize and numpy processing
            if self.config.resize:
                rgb_img = rgb_img.resize(
                    (self.config.resize[1], self.config.resize[0]),
                    Image.BILINEAR
                )
                depth_img = depth_img.resize(
                    (self.config.resize[1], self.config.resize[0]),
                    Image.BILINEAR
                )
            
            rgb_array = np.array(rgb_img).astype(np.float32) / 255.0
            depth_array = np.array(depth_img).astype(np.float32)
            depth_array = depth_array / 65535.0  # 16-bit max
            depth_array = np.expand_dims(depth_array, axis=-1)

            # Load mask if requested (legacy path only)
            if self.use_mask:
                mask_array = self._load_mask_array(identifier, target_size=rgb_img.size)
                mask_array = np.expand_dims(mask_array, axis=-1)
            else:
                mask_array = None
            
            # Apply legacy transforms if provided
            if self.transform:
                rgb_array = self.transform(rgb_array)
                depth_array = self.transform(depth_array)
            
            # Convert to tensors (HWC -> CHW)
            rgb_tensor = torch.from_numpy(rgb_array).permute(2, 0, 1)
            depth_tensor = torch.from_numpy(depth_array).permute(2, 0, 1)
            if mask_array is not None:
                mask_tensor = torch.from_numpy(mask_array).permute(2, 0, 1)
        # else: rgb_tensor and depth_tensor already created by rgbd_transform
        
        # Get calorie label
        if self.labels is not None:
            # Handle both original format (dish_0001) and flat format (train_dish_0001)
            label_id = identifier.split('_')[-1] if '_' in identifier else identifier
            label_id = f'dish_{label_id}' if not label_id.startswith('dish_') else label_id
            calorie = self.labels.get(label_id, 0.0)
            calorie_tensor = torch.tensor(calorie, dtype=torch.float32)
        else:
            calorie_tensor = torch.tensor(0.0, dtype=torch.float32)
        
        sample = {
            'rgb': rgb_tensor,
            'depth': depth_tensor,
            'calorie': calorie_tensor,
            'id': identifier
        }
        if mask_tensor is not None:
            sample['mask'] = mask_tensor
        return sample

    def _load_mask_array(self, identifier: str, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Load mask array in [0,1]. Returns zeros if mask is disabled or missing.
        target_size: (width, height)
        """
        width, height = target_size
        base_array = np.zeros((height, width), dtype=np.float32)

        if not self.use_mask or self.mask_dir is None:
            return base_array

        if not self._mask_dir_checked:
            if not self.mask_dir.exists():
                print(f"⚠️  Mask directory not found: {self.mask_dir}. Using zero masks.")
                self._mask_dir_checked = True
                self.use_mask = False
                return base_array
            self._mask_dir_checked = True

        mask_path = self._resolve_mask_path(identifier)
        if mask_path is None or not mask_path.exists():
            if not self._mask_missing_logged:
                print(f"⚠️  Mask not found for identifier '{identifier}'. Using zero mask.")
                self._mask_missing_logged = True
            return base_array

        try:
            mask_img = Image.open(mask_path).convert('L')
        except Exception:
            if not self._mask_missing_logged:
                print(f"⚠️  Failed to open mask at {mask_path}. Using zero mask.")
                self._mask_missing_logged = True
            return base_array

        if mask_img.size != target_size:
            mask_img = mask_img.resize(target_size, Image.NEAREST)

        mask_array = np.array(mask_img).astype(np.float32)
        if mask_array.max() > 1.0:
            mask_array = mask_array / 255.0

        # Ensure strictly 0 or 1 for safety
        mask_array = np.clip(mask_array, 0.0, 1.0)
        return mask_array

    def _resolve_mask_path(self, identifier: str) -> Optional[Path]:
        """
        Attempt to resolve mask path for a given identifier.
        """
        if self.mask_dir is None:
            return None

        candidates = self._candidate_mask_names(identifier)
        for candidate in candidates:
            mask_path = self.mask_dir / candidate
            if mask_path.exists():
                return mask_path
        return None

    def _candidate_mask_names(self, identifier: str) -> List[str]:
        """
        Generate candidate mask filenames for an identifier.
        """
        split_prefix = f'{self.split}_'
        variants = {identifier}

        if identifier.startswith(split_prefix):
            variants.add(identifier[len(split_prefix):])
        else:
            variants.add(f'{split_prefix}{identifier}')

        if '_' in identifier:
            parts = identifier.split('_', 1)
            if len(parts) == 2 and parts[1]:
                variants.add(parts[1])

        candidate_names = []
        suffixes = ['_food_mask.png', '_mask.png']
        for variant in variants:
            for suffix in suffixes:
                candidate_names.append(f'{variant}{suffix}')
        return candidate_names


def get_dataloaders(
    config: DataConfig,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders from config.
    
    Args:
        config: DataConfig object
        seed: Random seed for reproducibility
    
    Returns:
        train_loader, val_loader
    """
    # Create full dataset
    full_dataset = FlexibleCalorieDataset(config, split='train')
    
    # Split into train and validation
    total_size = len(full_dataset)
    val_size = int(total_size * config.val_split)
    train_size = total_size - val_size
    
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=generator
    )
    
    # Pin memory only for CUDA (not supported on MPS)
    use_pin_memory = torch.cuda.is_available()
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=use_pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=use_pin_memory
    )
    
    return train_loader, val_loader
