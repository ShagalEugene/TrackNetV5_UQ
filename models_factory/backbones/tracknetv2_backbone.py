import torch
import torch.nn as nn
from ..builder import BACKBONES
from ..basic import BasicConvBlock as ConvBlock


@BACKBONES.register_module
class TrackNetV2Backbone(nn.Module):
    def __init__(self, in_channels=9):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = ConvBlock(64, 128)
        self.conv4 = ConvBlock(128, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = ConvBlock(128, 256)
        self.conv6 = ConvBlock(256, 256)
        self.conv7 = ConvBlock(256, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv8 = ConvBlock(256, 512)
        self.conv9 = ConvBlock(512, 512)
        self.conv10 = ConvBlock(512, 512)

    def forward(self, x):
        features = {}
        x = self.conv1(x)
        x = self.conv2(x)
        features['skip1'] = x

        x = self.pool1(x)
        x = self.conv3(x)
        x = self.conv4(x)
        features['skip2'] = x

        x = self.pool2(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7(x)
        features['skip3'] = x

        x = self.pool3(x)
        x = self.conv8(x)
        x = self.conv9(x)
        x = self.conv10(x)
        features['bottleneck'] = x

        return features
