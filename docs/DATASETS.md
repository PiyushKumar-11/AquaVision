# Datasets & Data Preparation

AquaVision uses **three underwater vision datasets**, each serving a distinct role in enhancement training, cross-dataset evaluation, and marine object detection.

---

## 1. Dataset Summary

| Dataset | Purpose | Train | Validation | Held-Out Test | Total | Format |
|---|---|---:|---:|---:|---:|---|
| **UIEB** | Enhancement baseline training & evaluation | 760 | 40 | 90 | 890 | Paired Raw / Reference PNG |
| **LSUI** | Enhancement fine-tuning & cross-dataset eval | 3,423 | 427 | 429 | 4,279 | Paired Raw / Ground-Truth |
| **DUO** | Marine object detection (4 classes) | 5,336 | 1,335 | 1,111 | 7,782 | COCO JSON → YOLO TXT |
| **DUO_YOLO_Mixed** | Mixed original + APGNet-enhanced detection | 10,672 | 2,670 | 1,111 (orig) + 1,111 (enh) | — | YOLO TXT |

---

## 2. Enhancement Datasets (UIEB & LSUI)

### UIEB (Underwater Image Enhancement Benchmark)
- Source archives in notebook: `raw-890` (890 degraded PNGs) and `reference-890` (890 reference PNGs), verified 890/890 filename matches.
- Split into `train/` (760), `val/` (40), `test/` (90).
- Augmentation (`src/dataset.py`): Training images are resized to `288x288`, randomly cropped to `256x256`, and randomly horizontally flipped (`p=0.5`). Validation/test images are resized to `256x256`.

### LSUI (Large-Scale Underwater Image Dataset)
- Split into `3,423` train / `427` validation / `429` held-out test pairs.
- Used for Stage 2 fine-tuning and Stage 3 balanced mixed UIEB+LSUI training.

---

## 3. Detection Dataset (DUO & `DUO_YOLO_Mixed`)

### Original DUO Dataset
- Source archive contained `6,671` training images (`instances_train.json`) and `1,111` test images (`instances_test.json`) — `7,782` images total.
- Converted from COCO JSON annotations to YOLO format with an 80/20 train/val split:
  - **Train**: `5,336` images / `5,336` labels
  - **Validation**: `1,335` images / `1,335` labels
  - **Held-out Test**: `1,111` images / `1,111` labels (`10,517` ground-truth instances)
- Integrity checks verified zero missing labels and zero extra labels across all splits.

### Four Marine Object Classes
| Class ID | Class Name | Description |
|---:|---|---|
| `0` | `holothurian` | Sea cucumbers |
| `1` | `echinus` | Sea urchins |
| `2` | `scallop` | Scallops |
| `3` | `starfish` | Starfish / sea stars |

![DUO Ground-Truth Samples](../assets/duo_ground_truth_samples.jpg)

### APGNet-Enhanced DUO & `DUO_YOLO_Mixed`
- All `6,671` DUO training images (~1h 30m on T4 GPU) and `1,111` test images (~15m) were enhanced using the mixed-trained `APGNet` checkpoint (`checkpoints/mixed/best.pt`).
- `DUO_YOLO_Mixed` combines original and APGNet-enhanced training/validation sets while preserving exact bounding-box labels:
  - **Mixed Train**: `10,672` images (`5,336` original + `5,336` enhanced)
  - **Mixed Validation**: `2,670` images (`1,335` original + `1,335` enhanced, `25,504` instances)

---

## 4. Expected Local Directory Layout

Large datasets and archives are excluded from Git via `.gitignore`. To reproduce experiments locally or in Colab:

```text
data/
├── train/
│   ├── raw/   # PNGs
│   └── ref/   # Matching PNGs
├── val/
│   ├── raw/
│   └── ref/
└── test/
    ├── raw/
    └── ref/
```

For YOLO training, create a `data.yaml` pointing to your local `DUO_YOLO` or `DUO_YOLO_Mixed` `train/images` and `val/images` directories with:
```yaml
nc: 4
names: ['holothurian', 'echinus', 'scallop', 'starfish']
```
