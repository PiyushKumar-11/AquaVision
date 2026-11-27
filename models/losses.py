"""Multi-term training loss for APGNet underwater image enhancement."""

import torch
import torch.nn.functional as F
from pytorch_msssim import ssim


def calculate_loss(
    pred: dict[str, torch.Tensor],
    raw: torch.Tensor,
    ref: torch.Tensor,
) -> torch.Tensor:
    """Compute weighted reconstruction, SSIM, fusion, physics, uncertainty, and color losses."""
    enhanced = pred["out"]
    fused = pred["fuse"]
    uncertainty = pred["uncertainty"]
    transmission = pred["transmission"]
    background = pred["background"]

    # 1. Pixel reconstruction loss
    l1_loss = F.l1_loss(enhanced, ref)

    # 2. Structural similarity loss
    ssim_loss = 1 - ssim(enhanced, ref, data_range=1.0, size_average=True)

    # 3. Fusion supervision loss
    fusion_loss = F.l1_loss(fused, ref)

    # 4. Physics consistency loss
    reconstructed_raw = fused * transmission + background * (1 - transmission)
    physics_loss = F.l1_loss(reconstructed_raw, raw)

    # 5. Uncertainty-aware loss
    error = (fused.detach() - ref).abs().mean(dim=1, keepdim=True)
    uncertainty_loss = (error * torch.exp(-uncertainty) + uncertainty).mean()

    # 6. Color consistency loss
    color_loss = F.l1_loss(enhanced.mean(dim=(2, 3)), ref.mean(dim=(2, 3)))

    return (
        1.0 * l1_loss
        + 0.2 * ssim_loss
        + 0.5 * fusion_loss
        + 0.1 * physics_loss
        + 0.1 * uncertainty_loss
        + 0.05 * color_loss
    )
