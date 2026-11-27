"""APGNet-inspired underwater image enhancement architecture.

Extracted from the AquaVision training notebook (144,990 parameters at ch=16).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create a 3x3 convolution block with GroupNorm and GELU activation."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class SmallUNet(nn.Module):
    """Lightweight 3-level U-Net encoder-decoder used across APGNet branches."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, ch: int = 16):
        super().__init__()

        self.enc1 = conv_block(in_channels, ch)
        self.enc2 = conv_block(ch, ch * 2)
        self.enc3 = conv_block(ch * 2, ch * 4)

        self.dec2 = conv_block(ch * 6, ch * 2)
        self.dec1 = conv_block(ch * 3, ch)

        self.head = nn.Conv2d(ch, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))

        d2 = F.interpolate(
            e3,
            size=e2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(
            d2,
            size=e1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


class APGNet(nn.Module):
    """Adaptive Physics-Guided Network for underwater image enhancement.

    Combines a physics-based underwater image formation branch (transmission map
    and global background illumination) with a learned residual detail branch via
    an adaptive fusion gate, followed by uncertainty-guided refinement.
    """

    def __init__(self, ch: int = 16):
        super().__init__()

        # Physics branch: estimates transmission map
        self.physics = SmallUNet(3, 3, ch)

        # Global background light estimator
        self.background = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
            nn.Sigmoid(),
        )

        # Detail enhancement branch
        self.detail = SmallUNet(3, 3, ch)

        # Adaptive fusion gate
        self.gate = nn.Sequential(
            conv_block(9, 16),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )

        # Uncertainty prediction branch
        self.uncertainty = SmallUNet(3, 1, 8)

        # Final refinement branch
        self.refine = nn.Sequential(
            conv_block(7, 32),
            conv_block(32, 32),
            nn.Conv2d(32, 3, 1),
        )

        # Start detail and refinement corrections near zero
        nn.init.zeros_(self.detail.head.weight)
        nn.init.zeros_(self.detail.head.bias)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # 1. Estimate transmission map
        transmission = torch.sigmoid(self.physics(x)).clamp(0.05, 1.0)

        # 2. Estimate background illumination
        background = self.background(x)[:, :, None, None]

        # 3. Physics-guided restoration
        physics_output = ((x - background * (1 - transmission)) / transmission).clamp(0, 1)

        # 4. Learned detail enhancement
        detail_output = (x + self.detail(x)).clamp(0, 1)

        # 5. Adaptive fusion
        gate = self.gate(torch.cat([x, physics_output, detail_output], dim=1))
        fused = gate * physics_output + (1 - gate) * detail_output

        # 6. Predict uncertainty
        uncertainty = 3 * torch.tanh(self.uncertainty(fused) / 3)

        # 7. Uncertainty-guided refinement
        correction = self.refine(torch.cat([x, fused, uncertainty], dim=1))
        output = (fused + torch.sigmoid(uncertainty) * correction).clamp(0, 1)

        return {
            "out": output,
            "fuse": fused,
            "phys": physics_output,
            "detail": detail_output,
            "uncertainty": uncertainty,
            "transmission": transmission,
            "background": background,
            "gate": gate,
        }
