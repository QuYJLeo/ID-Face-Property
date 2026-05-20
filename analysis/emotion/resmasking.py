import torch
import torch.nn as nn
from .resnet import BasicBlock, ResNet
from .masking import masking

class ResMasking(ResNet):
    """ResNet-based model with masking modules for emotion recognition."""

    def __init__(self, in_channels=3, num_classes=8):
        """
        Initialize ResMasking model.
        
        Args:
            in_channels: Number of input channels (default: 3 for RGB).
            num_classes: Number of emotion classes (default: 8).
        """
        super(ResMasking, self).__init__(block=BasicBlock, layers=[3, 4, 6, 3], in_channels=in_channels, num_classes=num_classes)
        self.fc = nn.Linear(512, num_classes)
        self.mask1 = masking(64, 64, depth=4)
        self.mask2 = masking(128, 128, depth=3)
        self.mask3 = masking(256, 256, depth=2)
        self.mask4 = masking(512, 512, depth=1)
        self.taskname = "emotion"

    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor (batch_size, 3, 224, 224).
            
        Returns:
            Emotion classification logits.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # 56

        x = self.layer1(x)  # 56
        m = self.mask1(x)
        x = x * (1 + m)

        x = self.layer2(x)  # 28
        m = self.mask2(x)
        x = x * (1 + m)

        x = self.layer3(x)  # 14
        m = self.mask3(x)
        x = x * (1 + m)

        x = self.layer4(x)  # 7
        m = self.mask4(x)
        x = x * (1 + m)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.fc(x)
        return x


def resmasking(num_classes=8):
    """
    Create ResMasking model with dropout layer.
    
    Args:
        num_classes: Number of emotion classes.
        
    Returns:
        ResMasking model instance with dropout layer.
    """
    model = ResMasking(num_classes=num_classes)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )
    return model

