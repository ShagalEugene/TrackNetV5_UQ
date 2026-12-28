import torch
import torch.nn as nn
from ..builder import HEADS


class HeadConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.conv(x)


@HEADS.register_module
class TrackNetV2Head(nn.Module):
    def __init__(self, in_channels=64, out_channels=3):
        super().__init__()
        self.head = HeadConvBlock(in_channels, out_channels)

    def forward(self, x):
        return self.head(x)
