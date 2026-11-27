# AquaVision System & Model Architecture

AquaVision implements a **two-stage sequential computer vision pipeline**:

1. **Stage 1 — Underwater Image Enhancement (`APGNet`)**: Restores color balance, contrast, and visibility from degraded underwater RGB images.
2. **Stage 2 — Marine Object Detection (`YOLO11n`)**: Detects four benthic marine organism classes (`holothurian`, `echinus`, `scallop`, `starfish`) on the enhanced output.

---

## 1. Enhancement Architecture: `APGNet` (`models/apgnet.py`)

> **Note:** As documented in the project presentation, `APGNet` in AquaVision is a **custom APGNet-inspired CNN** (144,990 parameters at `ch=16`) rather than an exact reproduction of the original published APGNet paper.

### Core Building Block: `SmallUNet`

A lightweight 3-level encoder–decoder U-Net:
- `conv_block(in_c, out_c)`: `Conv2d(3x3, padding=1)` → `GroupNorm(8, out_c)` → `GELU`
- Encoder: `enc1 (ch)` → `max_pool2d(2)` → `enc2 (2*ch)` → `max_pool2d(2)` → `enc3 (4*ch)`
- Decoder: Bilinear upsampling + skip concatenation (`dec2`, `dec1`) → `1x1 Conv2d` head.

### Dual-Branch + Uncertainty-Guided Fusion (`APGNet(ch=16)`)

1. **Physics-Guided Branch**:
   - `self.physics = SmallUNet(3, 3, ch=16)` estimates the transmission map $T(x) = \text{clamp}(\sigma(\cdot), 0.05, 1.0)$.
   - `self.background` (`AdaptiveAvgPool2d(1) → Flatten → Linear(3, 16) → ReLU → Linear(16, 3) → Sigmoid`) estimates global background illumination $B$.
   - Physical inversion:
     $$J_{\text{phys}}(x) = \text{clamp}\left(\frac{I(x) - B(1 - T(x))}{T(x)},\; 0,\; 1\right)$$

2. **Learned Detail Enhancement Branch**:
   - `self.detail = SmallUNet(3, 3, ch=16)` (head weights/biases zero-initialized) predicts a residual detail correction:
     $$J_{\text{detail}}(x) = \text{clamp}(I(x) + \text{detail}(I(x)),\; 0,\; 1)$$

3. **Adaptive Fusion Gate**:
   - `self.gate` takes `[I, J_phys, J_detail]` (9 channels) and outputs a 1-channel spatial blending mask $G \in (0, 1)$:
     $$J_{\text{fuse}} = G \cdot J_{\text{phys}} + (1 - G) \cdot J_{\text{detail}}$$

4. **Uncertainty-Guided Refinement**:
   - `self.uncertainty = SmallUNet(3, 1, ch=8)` predicts log-uncertainty $U = 3 \tanh(\cdot / 3)$.
   - `self.refine` takes `[I, J_fuse, U]` (7 channels) and predicts a refinement residual (zero-initialized final layer):
     $$J_{\text{out}} = \text{clamp}(J_{\text{fuse}} + \sigma(U) \cdot \text{refine}(\cdot),\; 0,\; 1)$$

![APGNet Internal Visualization](../assets/apgnet_internal_visualization.png)

---

## 2. Enhancement Multi-Term Loss (`models/losses.py`)

`calculate_loss(pred, raw, ref)` combines six terms:

| Loss Term | Weight | Formulation | Purpose |
|---|---:|---|---|
| Pixel Reconstruction (`l1_loss`) | `1.0` | `L1(out, ref)` | Direct pixel fidelity |
| Structural Similarity (`ssim_loss`) | `0.2` | `1 - SSIM(out, ref)` | Structural & perceptual quality |
| Fusion Supervision (`fusion_loss`) | `0.5` | `L1(fuse, ref)` | Supervises pre-refinement fusion |
| Physics Consistency (`physics_loss`) | `0.1` | `L1(fuse * T + B * (1 - T), raw)` | Enforces underwater image formation model |
| Uncertainty-Aware (`uncertainty_loss`) | `0.1` | `mean(|fuse.detach() - ref| * exp(-U) + U)` | Aleatoric uncertainty calibration |
| Color Consistency (`color_loss`) | `0.05` | `L1(mean_HW(out), mean_HW(ref))` | Global channel-wise color balance |

---

## 3. Object Detection Architecture: `YOLO11n`

- **Model**: Ultralytics `YOLO11n` (nano variant)
- **Reported Mixed-Model Summary**: 101 layers, 2,597,780 parameters, 6.4 GFLOPs
- **Input Resolution**: `640 x 640`
- **Output Classes (4)**:
  - `0`: `holothurian` (sea cucumber)
  - `1`: `echinus` (sea urchin)
  - `2`: `scallop`
  - `3`: `starfish`

---

## 4. Inference Preprocessing & Pipeline

During dashboard / end-to-end inference (`app/dashboard.py`):
1. Convert input image to RGB and normalize to `[0, 1]`.
2. Apply right/bottom **replication padding** so width and height are divisible by `16`.
3. Run `APGNet` under `torch.inference_mode()` on CPU (`torch.set_num_threads(2)`).
4. Crop back to original `(height, width)`, clamp to `[0, 1]`, and convert to `uint8` PIL RGB.
5. Pass the enhanced image to custom-trained `YOLO11n` (`imgsz=640`, `conf=0.25`, `device="cpu"`).
