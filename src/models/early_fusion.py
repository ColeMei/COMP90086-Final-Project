import torch
import torch.nn as nn
from .components import ResidualConvBlock, SEBlock, ASPPLite, SelfAttention, SpatialAttention


class EarlyFusionCNN(nn.Module):
    """
    Early Fusion baseline: concatenate RGB (3 channels) + depth (1 channel) 
    into 4-channel input, then process through a simple CNN.
    
    Architecture:
    - Input: 4 x 480 x 640 (RGB + depth)
    - Conv blocks: gradually reduce spatial dimensions, increase channels
    - Fully connected: regression head to predict single calorie value
    """
    
    def __init__(self, input_channels=4, dropout_rate=0.3, variant: str = 'baseline'):
        super(EarlyFusionCNN, self).__init__()
        self.variant = variant

        # Depth-aware variant: learnable channel weighting
        if self.variant == 'depth_aware':
            # Learnable weights for RGB and depth channels
            self.rgb_weight = nn.Parameter(torch.ones(1))
            self.depth_weight = nn.Parameter(torch.ones(1))

            # Same architecture as res_se_dilated
            self.stem = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.layer1 = nn.Sequential(
                ResidualConvBlock(32, 32),
                SEBlock(32),
                nn.MaxPool2d(2, 2)
            )
            self.layer2 = nn.Sequential(
                ResidualConvBlock(32, 64),
                SEBlock(64),
                nn.MaxPool2d(2, 2)
            )
            self.layer3 = nn.Sequential(
                ResidualConvBlock(64, 128),
                SEBlock(128),
                nn.MaxPool2d(2, 2)
            )
            self.layer4 = nn.Sequential(
                ResidualConvBlock(128, 256),
                SEBlock(256),
                nn.MaxPool2d(2, 2)
            )
            self.aspp = ASPPLite(256)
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
        elif self.variant == 'res_se_dilated_dual_attention':
            # Enhanced encoder with residual + SE + ASPP + dual attention
            self.stem = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.layer1 = nn.Sequential(
                ResidualConvBlock(32, 32),
                SEBlock(32),
                nn.MaxPool2d(2, 2)
            )
            self.layer2 = nn.Sequential(
                ResidualConvBlock(32, 64),
                SEBlock(64),
                nn.MaxPool2d(2, 2)
            )
            self.layer3 = nn.Sequential(
                ResidualConvBlock(64, 128),
                SEBlock(128),
                nn.MaxPool2d(2, 2)
            )
            self.layer4 = nn.Sequential(
                ResidualConvBlock(128, 256),
                SEBlock(256),
                nn.MaxPool2d(2, 2)
            )

            # ASPP for multi-scale features
            self.aspp = ASPPLite(256)

            # Dual attention modules
            self.self_attention = SelfAttention(256, reduction=8)
            self.spatial_attention = SpatialAttention(256, reduction=16)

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
        elif self.variant == 'res_se_dilated':
            # Upgraded encoder with residual + SE + ASPP-lite
            self.stem = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.layer1 = nn.Sequential(
                ResidualConvBlock(32, 32),
                SEBlock(32),
                nn.MaxPool2d(2, 2)
            )
            self.layer2 = nn.Sequential(
                ResidualConvBlock(32, 64),
                SEBlock(64),
                nn.MaxPool2d(2, 2)
            )
            self.layer3 = nn.Sequential(
                ResidualConvBlock(64, 128),
                SEBlock(128),
                nn.MaxPool2d(2, 2)
            )
            self.layer4 = nn.Sequential(
                ResidualConvBlock(128, 256),
                SEBlock(256),
                nn.MaxPool2d(2, 2)
            )
            self.aspp = ASPPLite(256, rates=(1, 2, 4))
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
        else:
            # Baseline encoder
            self.conv_blocks = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2)
            )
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
        # Concatenate RGB and depth along channel dimension
        if mask is not None:
            x = torch.cat([rgb, depth, mask], dim=1)
        else:
            # Depth-aware: apply learnable weights before concatenation
            if self.variant == 'depth_aware':
                rgb_weighted = rgb * self.rgb_weight
                depth_weighted = depth * self.depth_weight
                x = torch.cat([rgb_weighted, depth_weighted], dim=1)
            else:
                x = torch.cat([rgb, depth], dim=1)

        if self.variant == 'depth_aware':
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.aspp(x)
            x = self.global_avg_pool(x)
            x = x.view(x.size(0), -1)
            x = self.regressor(x)
        elif self.variant == 'res_se_dilated_dual_attention':
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.aspp(x)

            # Apply dual attention
            x = self.self_attention(x)
            x = self.spatial_attention(x)

            x = self.global_avg_pool(x)
            x = x.view(x.size(0), -1)
            x = self.regressor(x)
        elif self.variant == 'res_se_dilated':
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.aspp(x)
            x = self.global_avg_pool(x)
            x = x.view(x.size(0), -1)
            x = self.regressor(x)
        else:
            # Pass through baseline encoder
            x = self.conv_blocks(x)
            x = self.global_avg_pool(x)
            x = x.view(x.size(0), -1)
            x = self.regressor(x)
        
        return x.squeeze(1)  # (B,)
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
