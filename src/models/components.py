import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu(out)
        return out


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ASPPLite(nn.Module):
    def __init__(self, channels: int, rates=(1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=3, padding=r, dilation=r, bias=False)
            for r in rates
        ])
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.fuse = nn.Conv2d(channels * len(rates), channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x) for branch in self.branches]
        x = torch.cat(feats, dim=1)
        x = self.fuse(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class SelfAttention(nn.Module):
    """
    Self-attention module for feature refinement.
    Allows features to attend to other spatial locations.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        # Query, Key, Value projections
        self.query = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.key = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.value = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Output projection
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Learnable scaling parameter
        self.gamma = nn.Parameter(torch.zeros(1))

        # Normalization
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) input feature map
        Returns:
            (B, C, H, W) attention-refined feature map
        """
        B, C, H, W = x.size()

        # Generate Q, K, V
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)  # (B, HW, C//r)
        k = self.key(x).view(B, -1, H * W)                      # (B, C//r, HW)
        v = self.value(x).view(B, -1, H * W)                    # (B, C, HW)

        # Attention weights
        attention = torch.bmm(q, k)  # (B, HW, HW)
        attention = self.softmax(attention)

        # Apply attention to values
        out = torch.bmm(v, attention.permute(0, 2, 1))  # (B, C, HW)
        out = out.view(B, C, H, W)

        # Output projection and residual connection
        out = self.out_proj(out)
        out = self.gamma * out + x

        return out


class SpatialAttention(nn.Module):
    """
    Spatial attention module that learns to focus on important spatial regions.
    Generates attention weights for each spatial location.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(channels // reduction, channels // reduction, kernel_size=3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(channels // reduction, 1, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels // reduction)
        self.bn2 = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) input feature map
        Returns:
            (B, C, H, W) spatially-attended feature map
        """
        # Generate spatial attention map
        att = self.conv1(x)
        att = self.bn1(att)
        att = self.relu(att)

        att = self.conv2(att)
        att = self.bn2(att)
        att = self.relu(att)

        att = self.conv3(att)  # (B, 1, H, W)
        att = self.sigmoid(att)

        # Apply spatial attention
        return x * att


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention between RGB and depth features.
    Allows each modality to attend to the other modality's features.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        # RGB attending to depth
        self.rgb_query = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.depth_key = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.depth_value = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Depth attending to RGB
        self.depth_query = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.rgb_key = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.rgb_value = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Output projections
        self.rgb_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.depth_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Learnable scaling
        self.gamma_rgb = nn.Parameter(torch.zeros(1))
        self.gamma_depth = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, rgb_feat: torch.Tensor, depth_feat: torch.Tensor) -> tuple:
        """
        Args:
            rgb_feat: (B, C, H, W) RGB feature map
            depth_feat: (B, C, H, W) depth feature map
        Returns:
            (rgb_enhanced, depth_enhanced): tuple of enhanced feature maps
        """
        B, C, H, W = rgb_feat.size()

        # RGB attending to depth
        rgb_q = self.rgb_query(rgb_feat).view(B, -1, H * W).permute(0, 2, 1)  # (B, HW, C//r)
        depth_k = self.depth_key(depth_feat).view(B, -1, H * W)               # (B, C//r, HW)
        depth_v = self.depth_value(depth_feat).view(B, -1, H * W)             # (B, C, HW)

        rgb_att = torch.bmm(rgb_q, depth_k)  # (B, HW, HW)
        rgb_att = self.softmax(rgb_att)
        rgb_enhanced = torch.bmm(depth_v, rgb_att.permute(0, 2, 1))  # (B, C, HW)
        rgb_enhanced = rgb_enhanced.view(B, C, H, W)
        rgb_enhanced = self.rgb_out(rgb_enhanced)
        rgb_enhanced = self.gamma_rgb * rgb_enhanced + rgb_feat

        # Depth attending to RGB
        depth_q = self.depth_query(depth_feat).view(B, -1, H * W).permute(0, 2, 1)  # (B, HW, C//r)
        rgb_k = self.rgb_key(rgb_feat).view(B, -1, H * W)                           # (B, C//r, HW)
        rgb_v = self.rgb_value(rgb_feat).view(B, -1, H * W)                         # (B, C, HW)

        depth_att = torch.bmm(depth_q, rgb_k)  # (B, HW, HW)
        depth_att = self.softmax(depth_att)
        depth_enhanced = torch.bmm(rgb_v, depth_att.permute(0, 2, 1))  # (B, C, HW)
        depth_enhanced = depth_enhanced.view(B, C, H, W)
        depth_enhanced = self.depth_out(depth_enhanced)
        depth_enhanced = self.gamma_depth * depth_enhanced + depth_feat

        return rgb_enhanced, depth_enhanced


