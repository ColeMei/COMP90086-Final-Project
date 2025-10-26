import torch
import torch.nn as nn
from .components import ResidualConvBlock, SEBlock, ASPPLite, SpatialAttention


class VolumeEstimationNet(nn.Module):
    """
    Volume estimation network that processes RGB+depth to estimate food volume.
    Uses depth information heavily for 3D understanding.
    """
    
    def __init__(self, input_channels=4, dropout_rate=0.3):
        super(VolumeEstimationNet, self).__init__()
        
        # Enhanced encoder for volume estimation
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
        
        # ASPP for multi-scale volume understanding
        self.aspp = ASPPLite(256)
        
        # Spatial attention for focusing on food regions
        self.spatial_attention = SpatialAttention(256)
        
        # Volume regression head
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.volume_regressor = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
            nn.ReLU(inplace=True)  # Volume must be positive
        )
    
    def forward(self, rgb, depth):
        """
        Args:
            rgb: (B, 3, H, W) RGB image
            depth: (B, 1, H, W) depth image
        Returns:
            (B,) estimated volume in cm³
        """
        x = torch.cat([rgb, depth], dim=1)  # (B, 4, H, W)
        
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.aspp(x)
        x = self.spatial_attention(x)
        
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        volume = self.volume_regressor(x)
        
        return volume.squeeze(1)


class FoodDensityNet(nn.Module):
    """
    Food density estimation network that processes RGB to estimate calorie density.
    Focuses on food appearance, texture, and type recognition.
    """
    
    def __init__(self, input_channels=3, dropout_rate=0.3):
        super(FoodDensityNet, self).__init__()
        
        # RGB-focused encoder for food type/density estimation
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
        
        # ASPP for multi-scale texture understanding
        self.aspp = ASPPLite(256)
        
        # Spatial attention for food region focus
        self.spatial_attention = SpatialAttention(256)
        
        # Density regression head
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.density_regressor = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
            nn.ReLU(inplace=True)  # Density must be positive
        )
    
    def forward(self, rgb):
        """
        Args:
            rgb: (B, 3, H, W) RGB image
        Returns:
            (B,) estimated calorie density in cal/cm³
        """
        x = self.stem(rgb)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.aspp(x)
        x = self.spatial_attention(x)
        
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        density = self.density_regressor(x)
        
        return density.squeeze(1)


class VolumeBasedCalorieEstimator(nn.Module):
    """
    Two-stage calorie estimation: Volume × Density = Calories
    
    Stage 1: RGB + Depth → Volume estimation
    Stage 2: RGB → Food density estimation  
    Final: Calories = Volume × Density
    
    This approach is more physically grounded than direct regression.
    """
    
    def __init__(self, dropout_rate=0.3):
        super(VolumeBasedCalorieEstimator, self).__init__()
        
        self.volume_net = VolumeEstimationNet(input_channels=4, dropout_rate=dropout_rate)
        self.density_net = FoodDensityNet(input_channels=3, dropout_rate=dropout_rate)
        
        # Learnable scaling factors (initialized to reasonable values)
        self.volume_scale = nn.Parameter(torch.tensor(1.0))  # Volume scaling
        self.density_scale = nn.Parameter(torch.tensor(1.0))  # Density scaling
        self.bias = nn.Parameter(torch.tensor(0.0))  # Additive bias
    
    def forward(self, rgb, depth, mask=None):
        """
        Args:
            rgb: (B, 3, H, W) RGB image
            depth: (B, 1, H, W) depth image  
            mask: Optional mask (ignored for now)
        Returns:
            (B,) predicted calories
        """
        # Stage 1: Estimate volume from RGB + depth
        volume = self.volume_net(rgb, depth)  # (B,)
        
        # Stage 2: Estimate density from RGB
        density = self.density_net(rgb)  # (B,)
        
        # Final: Calories = Volume × Density (with learnable scaling)
        calories = (self.volume_scale * volume) * (self.density_scale * density) + self.bias
        
        return calories
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_intermediate_outputs(self, rgb, depth):
        """
        Get intermediate volume and density predictions for analysis.
        Useful for debugging and understanding model behavior.
        """
        with torch.no_grad():
            volume = self.volume_net(rgb, depth)
            density = self.density_net(rgb)
            calories = (self.volume_scale * volume) * (self.density_scale * density) + self.bias
            
            return {
                'volume': volume.cpu().numpy(),
                'density': density.cpu().numpy(), 
                'calories': calories.cpu().numpy(),
                'volume_scale': self.volume_scale.item(),
                'density_scale': self.density_scale.item(),
                'bias': self.bias.item()
            }
