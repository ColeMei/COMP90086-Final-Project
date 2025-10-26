import torch
import torch.nn as nn
from .components import ResidualConvBlock, SEBlock, ASPPLite, SpatialAttention


class MultiScaleFusionCNN(nn.Module):
    """
    Multi-scale fusion architecture that combines RGB and depth features
    at multiple resolution levels for richer feature representation.
    
    Architecture:
    - Separate RGB and depth encoders
    - Fusion at multiple scales (early, mid, late)
    - Feature pyramid-like structure
    - Final regression head
    """
    
    def __init__(self, rgb_in_channels=3, depth_in_channels=1, dropout_rate=0.3):
        super(MultiScaleFusionCNN, self).__init__()
        self.rgb_in_channels = rgb_in_channels
        self.depth_in_channels = depth_in_channels
        
        # RGB encoder
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(rgb_in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.rgb_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
        self.rgb_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
        self.rgb_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
        self.rgb_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))
        
        # Depth encoder
        self.dep_stem = nn.Sequential(
            nn.Conv2d(depth_in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.dep_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
        self.dep_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
        self.dep_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
        self.dep_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))
        
        # Multi-scale fusion modules
        self.fusion_l1 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, bias=False),  # 32 + 32 -> 32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.fusion_l2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),  # 64 + 64 -> 64
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.fusion_l3 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1, bias=False),  # 128 + 128 -> 128
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.fusion_l4 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1, bias=False),  # 256 + 256 -> 256
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # Spatial attention for each fusion level
        self.spatial_att_l1 = SpatialAttention(32)
        self.spatial_att_l2 = SpatialAttention(64)
        self.spatial_att_l3 = SpatialAttention(128)
        self.spatial_att_l4 = SpatialAttention(256)
        
        # Feature aggregation - combine multi-scale features
        # Upsample lower resolution features to match highest resolution
        self.upsample_l2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample_l3 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        self.upsample_l4 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        
        # Final fusion of multi-scale features
        self.final_fusion = nn.Sequential(
            nn.Conv2d(32 + 64 + 128 + 256, 256, kernel_size=3, padding=1, bias=False),  # 480 -> 256
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            ASPPLite(256),
            SpatialAttention(256)
        )
        
        # Global pooling and regression head
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )
    
    def forward(self, rgb, depth, mask=None):
        """
        Args:
            rgb: (B, 3, H, W) RGB image tensor
            depth: (B, 1, H, W) depth image tensor
            mask: Optional (B, 1, H, W) binary mask tensor
        
        Returns:
            (B, 1) predicted calorie values
        """
        if mask is not None:
            rgb = torch.cat([rgb, mask], dim=1)
            depth = torch.cat([depth, mask], dim=1)
        
        # RGB encoder forward pass
        rgb_stem = self.rgb_stem(rgb)
        rgb_l1 = self.rgb_l1(rgb_stem)      # (B, 32, H/2, W/2)
        rgb_l2 = self.rgb_l2(rgb_l1)       # (B, 64, H/4, W/4)
        rgb_l3 = self.rgb_l3(rgb_l2)       # (B, 128, H/8, W/8)
        rgb_l4 = self.rgb_l4(rgb_l3)       # (B, 256, H/16, W/16)
        
        # Depth encoder forward pass
        dep_stem = self.dep_stem(depth)
        dep_l1 = self.dep_l1(dep_stem)      # (B, 32, H/2, W/2)
        dep_l2 = self.dep_l2(dep_l1)       # (B, 64, H/4, W/4)
        dep_l3 = self.dep_l3(dep_l2)       # (B, 128, H/8, W/8)
        dep_l4 = self.dep_l4(dep_l3)       # (B, 256, H/16, W/16)
        
        # Multi-scale fusion
        fused_l1 = self.fusion_l1(torch.cat([rgb_l1, dep_l1], dim=1))
        fused_l1 = self.spatial_att_l1(fused_l1)
        
        fused_l2 = self.fusion_l2(torch.cat([rgb_l2, dep_l2], dim=1))
        fused_l2 = self.spatial_att_l2(fused_l2)
        
        fused_l3 = self.fusion_l3(torch.cat([rgb_l3, dep_l3], dim=1))
        fused_l3 = self.spatial_att_l3(fused_l3)
        
        fused_l4 = self.fusion_l4(torch.cat([rgb_l4, dep_l4], dim=1))
        fused_l4 = self.spatial_att_l4(fused_l4)
        
        # Upsample to common resolution (l1 resolution: H/2, W/2)
        fused_l2_up = self.upsample_l2(fused_l2)  # (B, 64, H/2, W/2)
        fused_l3_up = self.upsample_l3(fused_l3)  # (B, 128, H/2, W/2)
        fused_l4_up = self.upsample_l4(fused_l4)  # (B, 256, H/2, W/2)
        
        # Concatenate multi-scale features
        multi_scale_features = torch.cat([
            fused_l1,      # (B, 32, H/2, W/2)
            fused_l2_up,   # (B, 64, H/2, W/2)
            fused_l3_up,   # (B, 128, H/2, W/2)
            fused_l4_up    # (B, 256, H/2, W/2)
        ], dim=1)  # (B, 480, H/2, W/2)
        
        # Final fusion and processing
        final_features = self.final_fusion(multi_scale_features)  # (B, 256, H/2, W/2)
        
        # Global pooling and regression
        final_features = self.global_avg_pool(final_features)  # (B, 256, 1, 1)
        final_features = final_features.view(final_features.size(0), -1)  # (B, 256)
        output = self.regressor(final_features)  # (B, 1)
        
        return output.squeeze(1)  # (B,)
    
    def count_parameters(self):
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
