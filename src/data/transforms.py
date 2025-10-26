"""
Data augmentation transforms for RGB-D images.
Ensures synchronized geometric transformations across modalities.
"""

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
import random
from PIL import Image
from typing import Tuple, Optional


class RGBDepthTransform:
    """
    Synchronized augmentation for RGB and depth images.
    
    Key features:
    - Geometric transforms (resize, crop, flip) are synchronized via shared random seed
    - Color transforms (jitter) applied only to RGB
    - Depth remains geometrically aligned with RGB
    
    Args:
        size: Target size after resize (height, width)
        crop_size: Target size after center crop (height, width)
        hflip_p: Horizontal flip probability
        brightness: Brightness jitter range
        contrast: Contrast jitter range
        saturation: Saturation jitter range
        is_training: Whether to apply augmentation (False = validation mode)
    """

    def __init__(self, 
                 size: Tuple[int, int] = (336, 448),
                 crop_size: Tuple[int, int] = (320, 430),
                 hflip_p: float = 0.5,
                 brightness: float = 0.1,
                 contrast: float = 0.1,
                 saturation: float = 0.05,
                 is_training: bool = True):
        self.size = size
        self.crop_size = crop_size
        self.hflip_p = hflip_p
        self.is_training = is_training
        
        # Color augmentation only for training
        if is_training and any([brightness, contrast, saturation]):
            self.color_jitter = transforms.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation
            )
        else:
            self.color_jitter = None

    def __call__(self, rgb_img: Image.Image, depth_img: Image.Image, mask_img: Optional[Image.Image] = None):
        """
        Apply synchronized transforms to RGB, depth, and optionally mask images.
        
        Args:
            rgb_img: PIL RGB image
            depth_img: PIL depth image (single channel)
            mask_img: Optional PIL mask image (single channel, binary 0/1)
        
        Returns:
            rgb_tensor: Tensor of shape (3, H, W) in range [0, 1]
            depth_tensor: Tensor of shape (1, H, W) - caller should normalize
            mask_tensor: Optional tensor of shape (1, H, W) if mask provided
        """
        # Generate shared random seed for geometric operations
        seed = torch.randint(0, 2**32, (1,)).item()
        random.seed(seed)
        torch.manual_seed(seed)

        # 1. Resize (synchronized)
        rgb_img = F.resize(rgb_img, self.size, interpolation=F.InterpolationMode.BILINEAR)
        depth_img = F.resize(depth_img, self.size, interpolation=F.InterpolationMode.BILINEAR)
        if mask_img is not None:
            mask_img = F.resize(mask_img, self.size, interpolation=F.InterpolationMode.NEAREST)  # Use NEAREST for binary mask

        # 2. Center crop (synchronized)
        rgb_img = F.center_crop(rgb_img, self.crop_size)
        depth_img = F.center_crop(depth_img, self.crop_size)
        if mask_img is not None:
            mask_img = F.center_crop(mask_img, self.crop_size)

        # 3. Random horizontal flip (synchronized, training only)
        if self.is_training and random.random() < self.hflip_p:
            rgb_img = F.hflip(rgb_img)
            depth_img = F.hflip(depth_img)
            if mask_img is not None:
                mask_img = F.hflip(mask_img)

        # 4. Color jitter (RGB only, training only)
        if self.is_training and self.color_jitter is not None:
            rgb_img = self.color_jitter(rgb_img)

        # 5. Convert to tensors
        rgb_tensor = F.to_tensor(rgb_img)  # Automatically scales to [0, 1]
        depth_tensor = F.to_tensor(depth_img)  # Keeps original values
        mask_tensor = F.to_tensor(mask_img) if mask_img is not None else None

        if mask_tensor is not None:
            return rgb_tensor, depth_tensor, mask_tensor
        return rgb_tensor, depth_tensor


class NoTransform:
    """
    Identity transform for backwards compatibility.
    Simply converts PIL images to tensors without augmentation.
    """
    
    def __call__(self, rgb_img: Image.Image, depth_img: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert PIL images to tensors without augmentation."""
        rgb_tensor = F.to_tensor(rgb_img)
        depth_tensor = F.to_tensor(depth_img)
        return rgb_tensor, depth_tensor
