import torch
import torch.nn as nn
from ..builder import NECKS
from ..basic import BasicConvBlock as ConvBlock


@NECKS.register_module
class TrackNetV2Neck(nn.Module):
    def __init__(self):
        super().__init__()
        self.ups1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv11 = ConvBlock(512 + 256, 256)
        self.conv12 = ConvBlock(256, 256)
        self.conv13 = ConvBlock(256, 256)

        self.ups2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv14 = ConvBlock(256 + 128, 128)
        self.conv15 = ConvBlock(128, 128)

        self.ups3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv16 = ConvBlock(128 + 64, 64)
        self.conv17 = ConvBlock(64, 64)

    def forward(self, features):
        skip1 = features['skip1']
        skip2 = features['skip2']
        skip3 = features['skip3']
        bottleneck = features['bottleneck']

        x = self.ups1(bottleneck)
        x = torch.cat([x, skip3], dim=1)
        x = self.conv13(self.conv12(self.conv11(x)))

        x = self.ups2(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.conv15(self.conv14(x))

        x = self.ups3(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.conv17(self.conv16(x))

        return x
