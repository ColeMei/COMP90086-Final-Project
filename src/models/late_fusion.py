import torch
import torch.nn as nn
from .components import ResidualConvBlock, SEBlock, ASPPLite, CrossModalAttention, SpatialAttention


class LateFusionCNN(nn.Module):
    """
    Late Fusion baseline: separate CNN streams for RGB and depth, 
    concatenate features, then pass to regression head.
    
    Architecture:
    - RGB stream: processes 3-channel RGB image
    - Depth stream: processes 1-channel depth image
    - Both streams have similar architecture (simple conv blocks)
    - Features are concatenated and passed to regression head
    """
    
    def __init__(self, dropout_rate=0.3, variant: str = 'baseline',
                 rgb_in_channels: int = 3, depth_in_channels: int = 1):
        super(LateFusionCNN, self).__init__()
        self.variant = variant
        self.rgb_in_channels = rgb_in_channels
        self.depth_in_channels = depth_in_channels

        if self.variant == 'res_se_aspp_postfusion':
            # BEST variant: Apply ASPP AFTER fusion (only 1 ASPP module, not 2)
            self.rgb_stem = nn.Sequential(
                nn.Conv2d(self.rgb_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.rgb_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.rgb_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.rgb_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.rgb_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))

            self.dep_stem = nn.Sequential(
                nn.Conv2d(self.depth_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.dep_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.dep_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.dep_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.dep_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))

            # Apply ASPP on fused features before global pooling
            self.concat_channels = 512
            self.fusion_conv = nn.Conv2d(self.concat_channels, 256, kernel_size=1, bias=False)
            self.fusion_bn = nn.BatchNorm2d(256)
            self.fusion_relu = nn.ReLU(inplace=True)
            self.aspp = ASPPLite(256)
            
            self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fuse_se = SEBlock(256)
            self.regressor = nn.Sequential(
                nn.Linear(256, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 1)
            )
        elif self.variant == 'res_se_cross_spatial_attention':
            # Enhanced variant: Residual + SE + Cross-modal + Spatial attention
            self.rgb_stem = nn.Sequential(
                nn.Conv2d(self.rgb_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.rgb_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.rgb_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.rgb_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.rgb_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))

            self.dep_stem = nn.Sequential(
                nn.Conv2d(self.depth_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.dep_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.dep_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.dep_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.dep_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))

            # Cross-modal attention between RGB and depth features
            self.cross_modal_attention = CrossModalAttention(256, reduction=8)

            # Spatial attention on fused features
            self.spatial_attention = SpatialAttention(512, reduction=16)  # 256 + 256 = 512

            self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.concat_size = 512
            self.regressor = nn.Sequential(
                nn.Linear(self.concat_size, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 1)
            )
        elif self.variant == 'res_se_only':
            # Fast variant: Residual + SE WITHOUT ASPP (for speed)
            self.rgb_stem = nn.Sequential(
                nn.Conv2d(self.rgb_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.rgb_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.rgb_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.rgb_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.rgb_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))

            self.dep_stem = nn.Sequential(
                nn.Conv2d(self.depth_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.dep_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.dep_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.dep_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.dep_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))

            self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.concat_size = 512
            self.fuse_se = SEBlock(self.concat_size)
            self.regressor = nn.Sequential(
                nn.Linear(self.concat_size, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 1)
            )
        elif self.variant == 'res_se_dilated':
            # Upgraded RGB stream
            self.rgb_stem = nn.Sequential(
                nn.Conv2d(self.rgb_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.rgb_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.rgb_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.rgb_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.rgb_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))
            self.rgb_aspp = ASPPLite(256)

            # Upgraded depth stream
            self.dep_stem = nn.Sequential(
                nn.Conv2d(self.depth_in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.dep_l1 = nn.Sequential(ResidualConvBlock(32, 32), SEBlock(32), nn.MaxPool2d(2, 2))
            self.dep_l2 = nn.Sequential(ResidualConvBlock(32, 64), SEBlock(64), nn.MaxPool2d(2, 2))
            self.dep_l3 = nn.Sequential(ResidualConvBlock(64, 128), SEBlock(128), nn.MaxPool2d(2, 2))
            self.dep_l4 = nn.Sequential(ResidualConvBlock(128, 256), SEBlock(256), nn.MaxPool2d(2, 2))
            self.dep_aspp = ASPPLite(256)

            self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.concat_size = 512
            self.fuse_se = SEBlock(self.concat_size)
            self.regressor = nn.Sequential(
                nn.Linear(self.concat_size, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 1)
            )
        else:
            # Baseline RGB stream
            self.rgb_stream = nn.Sequential(
                nn.Conv2d(self.rgb_in_channels, 32, kernel_size=3, padding=1),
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

            # Baseline depth stream
            self.depth_stream = nn.Sequential(
                nn.Conv2d(self.depth_in_channels, 32, kernel_size=3, padding=1),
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
            self.concat_size = 512
            self.regressor = nn.Sequential(
                nn.Linear(self.concat_size, 512),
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

        if self.variant == 'res_se_aspp_postfusion':
            r = self.rgb_stem(rgb)
            r = self.rgb_l1(r); r = self.rgb_l2(r); r = self.rgb_l3(r); r = self.rgb_l4(r)

            d = self.dep_stem(depth)
            d = self.dep_l1(d); d = self.dep_l2(d); d = self.dep_l3(d); d = self.dep_l4(d)

            # Concatenate at spatial level (before pooling)
            fused = torch.cat([r, d], dim=1)
            
            # Apply ASPP on fused features (only 1 ASPP module!)
            fused = self.fusion_conv(fused)
            fused = self.fusion_bn(fused)
            fused = self.fusion_relu(fused)
            fused = self.aspp(fused)
            
            # SE block
            fused = fused.view(fused.size(0), 256, -1, 1)
            fused = self.fuse_se(fused)
            
            # Global pool and regress
            fused = self.global_avg_pool(fused).view(fused.size(0), -1)
            output = self.regressor(fused)
        elif self.variant == 'res_se_cross_spatial_attention':
            # Process RGB and depth streams
            r = self.rgb_stem(rgb)
            r = self.rgb_l1(r); r = self.rgb_l2(r); r = self.rgb_l3(r); r = self.rgb_l4(r)

            d = self.dep_stem(depth)
            d = self.dep_l1(d); d = self.dep_l2(d); d = self.dep_l3(d); d = self.dep_l4(d)

            # Apply cross-modal attention
            r_enhanced, d_enhanced = self.cross_modal_attention(r, d)

            # Concatenate enhanced features
            fused_features = torch.cat([r_enhanced, d_enhanced], dim=1)  # (B, 512, H, W)

            # Apply spatial attention to fused features
            fused_features = self.spatial_attention(fused_features)

            # Global pooling and regression
            fused_features = self.global_avg_pool(fused_features)
            fused_features = fused_features.view(fused_features.size(0), -1)
            output = self.regressor(fused_features)
        elif self.variant == 'res_se_only':
            r = self.rgb_stem(rgb)
            r = self.rgb_l1(r); r = self.rgb_l2(r); r = self.rgb_l3(r); r = self.rgb_l4(r)
            r = self.global_avg_pool(r).view(r.size(0), -1)

            d = self.dep_stem(depth)
            d = self.dep_l1(d); d = self.dep_l2(d); d = self.dep_l3(d); d = self.dep_l4(d)
            d = self.global_avg_pool(d).view(d.size(0), -1)

            fused_features = torch.cat([r, d], dim=1)
            fused_features_4d = fused_features.view(fused_features.size(0), self.concat_size, 1, 1)
            fused_features_4d = self.fuse_se(fused_features_4d)
            fused_features = fused_features_4d.view(fused_features.size(0), -1)
            output = self.regressor(fused_features)
        elif self.variant == 'res_se_dilated':
            r = self.rgb_stem(rgb)
            r = self.rgb_l1(r); r = self.rgb_l2(r); r = self.rgb_l3(r); r = self.rgb_l4(r)
            r = self.rgb_aspp(r)
            r = self.global_avg_pool(r).view(r.size(0), -1)

            d = self.dep_stem(depth)
            d = self.dep_l1(d); d = self.dep_l2(d); d = self.dep_l3(d); d = self.dep_l4(d)
            d = self.dep_aspp(d)
            d = self.global_avg_pool(d).view(d.size(0), -1)

            fused_features = torch.cat([r, d], dim=1)
            # SE on fused features: reshape to (B, C, 1, 1)
            fused_features_4d = fused_features.view(fused_features.size(0), self.concat_size, 1, 1)
            fused_features_4d = self.fuse_se(fused_features_4d)
            fused_features = fused_features_4d.view(fused_features.size(0), -1)
            output = self.regressor(fused_features)
        else:
            # Baseline streams
            rgb_features = self.rgb_stream(rgb)
            rgb_features = self.global_avg_pool(rgb_features)
            rgb_features = rgb_features.view(rgb_features.size(0), -1)

            depth_features = self.depth_stream(depth)
            depth_features = self.global_avg_pool(depth_features)
            depth_features = depth_features.view(depth_features.size(0), -1)

            fused_features = torch.cat([rgb_features, depth_features], dim=1)
            output = self.regressor(fused_features)
        
        return output.squeeze(1)  # (B,)
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
