import torch
import torch.nn as nn

class MDD(nn.Module):
    """Motion Direction Decouple layer"""
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.2))
        self.b = nn.Parameter(torch.tensor(0.15))
        self.register_buffer('R_WEIGHT', torch.tensor(0.299).view(1, 1, 1, 1))
        self.register_buffer('G_WEIGHT', torch.tensor(0.587).view(1, 1, 1, 1))
        self.register_buffer('B_WEIGHT', torch.tensor(0.114).view(1, 1, 1, 1))

    def _rgb_to_luminance(self, img_tensor):
        R = img_tensor[:, 0:1]
        G = img_tensor[:, 1:2]
        B = img_tensor[:, 2:3]
        return (self.R_WEIGHT * R + self.G_WEIGHT * G + self.B_WEIGHT * B)

    def _power_normalization(self, input_tensor, a, b):
        return 1.0 / (1.0 + torch.exp(
            -(5.0 / (0.45 * torch.abs(torch.tanh(a)) + 1e-6)) *
            (torch.abs(input_tensor) - 0.6 * torch.tanh(b))))

    def forward(self, x):
        img_prev = x[:, 0:3]
        img_curr = x[:, 3:6]
        img_next = x[:, 6:9]

        lum_prev = self._rgb_to_luminance(img_prev)
        lum_curr = self._rgb_to_luminance(img_curr)
        lum_next = self._rgb_to_luminance(img_next)

        diff1 = lum_curr - lum_prev
        diff2 = lum_next - lum_curr

        b1 = self._power_normalization(torch.relu(diff1), self.a, self.b)
        d1 = self._power_normalization(torch.relu(-diff1), self.a, self.b)
        b2 = self._power_normalization(torch.relu(diff2), self.a, self.b)
        d2 = self._power_normalization(torch.relu(-diff2), self.a, self.b)

        return torch.cat([b1, d1, b2, d2], dim=1)
