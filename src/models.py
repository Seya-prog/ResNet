"""
models.py
---------
Two CIFAR-10 image classifiers built with matching depth/width so the
comparison in the report is as fair as possible:

  1. PlainCNN     - a plain stack of conv/BN/ReLU layers, NO skip connections.
  2. ResNetCIFAR  - the same stage/channel layout, but built from a
                    hand-written BasicBlock with identity/projection
                    shortcuts (the residual block from He et al. 2016).

Both networks follow the CIFAR-style ResNet design from the paper (section
4.2): an initial 3x3 conv, then three stages of blocks with feature maps of
size 32x32 / 16x16 / 8x8 and channel widths 16 / 32 / 64, then global average
pooling and a linear classifier. `n` blocks per stage gives depth = 6n+2.

No pretrained weights are used anywhere - every layer is initialized from
scratch, and BasicBlock is implemented here rather than imported from
torchvision.models.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Residual block (implemented from scratch - this is the core of the paper)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    """
    y = ReLU( F(x) + shortcut(x) )
    F(x) = BN(Conv3x3( ReLU(BN(Conv3x3(x))) ))

    shortcut(x) is:
      - the identity, when in_channels == out_channels and stride == 1
      - a 1x1 projection conv (+BN), when the block changes channels
        and/or spatial resolution (stride == 2)
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                                stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        needs_projection = (stride != 1) or (in_channels != out_channels * self.expansion)
        if needs_projection:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion),
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity      # <-- the residual addition
        out = self.relu(out)
        return out


class PlainBlock(nn.Module):
    """Exactly the same two-conv layout as BasicBlock, but WITHOUT the
    shortcut addition. Used only to build the plain-CNN baseline so that
    Model 1 and Model 2 differ by exactly one thing: the skip connection."""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                                stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)      # no addition with x here
        return out


# ---------------------------------------------------------------------------
# Shared "stage builder" backbone
# ---------------------------------------------------------------------------
class _CIFARBackbone(nn.Module):
    def __init__(self, block, num_blocks_per_stage=(3, 3, 3), num_classes=10):
        super().__init__()
        self.in_channels = 16

        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(block, 16, num_blocks_per_stage[0], stride=1)  # 32x32
        self.stage2 = self._make_stage(block, 32, num_blocks_per_stage[1], stride=2)  # 16x16
        self.stage3 = self._make_stage(block, 64, num_blocks_per_stage[2], stride=2)  # 8x8

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

        self._init_weights()

    def _make_stage(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, stride=s))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ---------------------------------------------------------------------------
# Public models
# ---------------------------------------------------------------------------
def PlainCNN(num_blocks_per_stage=(3, 3, 3), num_classes=10):
    """Model 1: plain CNN, no residual/skip connections. Default depth = 6*3+2 = 20 layers."""
    return _CIFARBackbone(PlainBlock, num_blocks_per_stage, num_classes)


def ResNetCIFAR(num_blocks_per_stage=(3, 3, 3), num_classes=10):
    """Model 2: residual CNN built from the hand-written BasicBlock above.
    Default depth = 6*3+2 = 20 layers, matching PlainCNN exactly."""
    return _CIFARBackbone(BasicBlock, num_blocks_per_stage, num_classes)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check: shapes and parameter counts.
    x = torch.randn(2, 3, 32, 32)

    plain = PlainCNN()
    res = ResNetCIFAR()

    print("PlainCNN  output shape:", plain(x).shape, "| trainable params:", count_parameters(plain))
    print("ResNet    output shape:", res(x).shape, "| trainable params:", count_parameters(res))
