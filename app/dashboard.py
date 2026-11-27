"""AquaVision Gradio Dashboard: APGNet Enhancement -> Custom YOLO11n Detection.

Adapted from Cell 125 of notebooks/aquavision_pipeline.ipynb for standalone
CPU execution with configurable checkpoint paths.
"""

import os
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.apgnet import APGNet

APGNET_CHECKPOINT = Path(
    os.environ.get("APGNET_CHECKPOINT", REPO_ROOT / "checkpoints" / "mixed" / "best.pt")
)
YOLO_CHECKPOINT = Path(
    os.environ.get(
        "YOLO_CHECKPOINT",
        REPO_ROOT / "weights" / "duo_mixed_original_enhanced_yolo11n_best.pt",
    )
)
DEVICE = os.environ.get("AQUAVISION_DEVICE", "cpu")
CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]

torch.set_num_threads(2)

_enhancer: APGNet | None = None
_detector: YOLO | None = None


def load_models() -> tuple[APGNet, YOLO]:
    """Load APGNet and custom YOLO11n checkpoints lazily."""
    global _enhancer, _detector

    if _enhancer is None:
        if not APGNET_CHECKPOINT.exists():
            raise FileNotFoundError(f"APGNet checkpoint not found: {APGNET_CHECKPOINT}")
        apg_checkpoint = torch.load(APGNET_CHECKPOINT, map_location=DEVICE, weights_only=True)
        enhancer = APGNet(ch=16).to(DEVICE)
        enhancer.load_state_dict(apg_checkpoint["model"])
        enhancer.eval()
        _enhancer = enhancer

    if _detector is None:
        if not YOLO_CHECKPOINT.exists():
            raise FileNotFoundError(f"YOLO11n checkpoint not found: {YOLO_CHECKPOINT}")
        _detector = YOLO(str(YOLO_CHECKPOINT))

    return _enhancer, _detector


def enhance_underwater_image(pil_image: Image.Image, enhancer: APGNet) -> Image.Image:
    """Enhance an underwater image using trained APGNet while preserving resolution."""
    image = pil_image.convert("RGB")
    width, height = image.size
    image_array = np.asarray(image).copy()

    tensor = (
        torch.from_numpy(image_array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .to(DEVICE)
        / 255.0
    )

    pad_w = (16 - width % 16) % 16
    pad_h = (16 - height % 16) % 16
    if pad_w or pad_h:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")

    with torch.inference_mode():
        enhanced = enhancer(tensor)["out"]

    enhanced = enhanced[:, :, :height, :width].clamp(0, 1)
    output_array = (
        (enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255)
        .round()
        .astype(np.uint8)
    )
    return Image.fromarray(output_array)


def detect_marine_objects(enhanced_image: Image.Image, detector: YOLO):
    """Run custom YOLO11n detection on the APGNet-enhanced image."""
    result = detector.predict(
        source=enhanced_image,
        imgsz=640,
        conf=0.25,
        device=DEVICE,
        verbose=False,
    )[0]

    annotated = result.plot()[:, :, ::-1].copy()
    detection_image = Image.fromarray(annotated)

    class_counts = {name: 0 for name in detector.names.values()}
    detection_rows = []

    if result.boxes is not None:
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        coordinates = result.boxes.xyxy.cpu().numpy()

        for cls, confidence, box in zip(classes, confidences, coordinates):
            class_name = detector.names[int(cls)]
            class_counts[class_name] += 1
            x1, y1, x2, y2 = box.tolist()
            detection_rows.append(
                [
                    class_name,
                    round(float(confidence), 3),
                    round(float(x1), 1),
                    round(float(y1), 1),
                    round(float(x2), 1),
                    round(float(y2), 1),
                ]
            )

    total_detections = sum(class_counts.values())
    return detection_image, detection_rows, class_counts, total_detections


def process_underwater_image(input_image: Image.Image):
    """End-to-end two-stage pipeline: APGNet enhancement followed by YOLO11n detection."""
    if input_image is None:
        raise gr.Error("Please upload or capture an underwater image.")

    enhancer, detector = load_models()
    total_start = time.time()

    enhancement_start = time.time()
    enhanced_image = enhance_underwater_image(input_image, enhancer)
    enhancement_time = time.time() - enhancement_start

    detection_start = time.time()
    detection_image, detection_rows, class_counts, total_detections = detect_marine_objects(
        enhanced_image, detector
    )
    detection_time = time.time() - detection_start

    total_time = time.time() - total_start

    summary = f"""
## Detection Results

### Total detected objects: {total_detections}

| Marine Species | Detections |
|---|---:|
| Holothurian | {class_counts.get("holothurian", 0)} |
| Echinus | {class_counts.get("echinus", 0)} |
| Scallop | {class_counts.get("scallop", 0)} |
| Starfish | {class_counts.get("starfish", 0)} |

---

### Processing Information

| Processing Stage | Time |
|---|---:|
| APGNet Enhancement | {enhancement_time:.3f} seconds |
| YOLO11n Detection | {detection_time:.3f} seconds |
| Total Processing | {total_time:.3f} seconds |

**Inference Device:** {DEVICE.upper()}
**Detection Confidence Threshold:** 0.25
**Image Resolution:** {input_image.width} x {input_image.height}
"""
    return enhanced_image, detection_image, detection_rows, summary


CUSTOM_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #041522, #082b3b, #061b2a);
    color: #e6faff;
}
h1 { color: #42e8e0 !important; text-align: center; font-size: 42px !important; font-weight: 800 !important; }
h2, h3 { color: #48dce8 !important; }
p, label { color: #d5edf5 !important; }
.panel { background: #0b2231 !important; border: 1px solid #176079 !important; border-radius: 15px !important; padding: 15px !important; }
button.primary { background: linear-gradient(90deg, #00b8c4, #087eaa) !important; color: white !important; border: none !important; font-weight: bold !important; }
button.primary:hover { filter: brightness(1.15); }
"""


def build_demo() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue="cyan", secondary_hue="teal", neutral_hue="slate")

    with gr.Blocks(theme=theme, css=CUSTOM_CSS, title="AquaVision Dashboard") as demo:
        gr.Markdown(
            """
            # AquaVision
            ### Underwater Image Enhancement & Marine Object Detection
            **APGNet Enhancement -> Custom YOLO11n Detection**
            """
        )
        gr.Markdown("---")

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["panel"]):
                gr.Markdown("## Input Underwater Image")
                input_image = gr.Image(
                    label="Upload or capture underwater image",
                    sources=["upload", "webcam"],
                    type="pil",
                    height=320,
                )
                run_button = gr.Button("Enhance & Detect", variant="primary", size="lg")
                clear_button = gr.Button("Clear Images")

            with gr.Column(scale=1, elem_classes=["panel"]):
                gr.Markdown("## APGNet Enhanced Image")
                enhanced_output = gr.Image(
                    label="Enhanced underwater output",
                    type="pil",
                    height=320,
                )

        gr.Markdown("---")

        with gr.Column(elem_classes=["panel"]):
            gr.Markdown(
                """
                ## Marine Object Detection
                Objects detected by the custom-trained YOLO11n model on the APGNet-enhanced image.
                """
            )
            detection_output = gr.Image(label="YOLO11n Detection Result", type="pil", height=450)

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["panel"]):
                gr.Markdown("## Detection Details")
                detection_table = gr.Dataframe(
                    headers=["Species", "Confidence", "X1", "Y1", "X2", "Y2"],
                    datatype=["str", "number", "number", "number", "number", "number"],
                    label="Detected object coordinates",
                    interactive=False,
                )

            with gr.Column(scale=1, elem_classes=["panel"]):
                gr.Markdown("## Species Statistics")
                summary_output = gr.Markdown("Upload an image to start processing.")

        run_button.click(
            fn=process_underwater_image,
            inputs=input_image,
            outputs=[enhanced_output, detection_output, detection_table, summary_output],
        )

        clear_button.click(
            fn=lambda: (None, None, None, [], "Upload an image to start processing."),
            inputs=[],
            outputs=[
                input_image,
                enhanced_output,
                detection_output,
                detection_table,
                summary_output,
            ],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(share=False)
