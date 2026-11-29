from torch import nn


class ConvNormMish(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=(stride + kernel_size - 2) // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Mish(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.mish = nn.Mish(inplace=True)

    def forward(self, features):
        residual = self.mish(self.bn1(self.conv1(features)))
        residual = self.bn2(self.conv2(residual))
        return self.mish(residual + features)
