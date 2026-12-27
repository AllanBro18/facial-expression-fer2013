"""Interactive Gradio demo comparing VGG-13, ResNet-18, and EfficientNet-B0 on FER2013."""

import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms

from src.train import build_model

CHECKPOINTS = {
    "VGG-13": Path("outputs/best_vgg13.pt"),
    "ResNet-18": Path("outputs/best_resnet18.pt"),
    "EfficientNet-B0": Path("outputs/best_efficientnet_b0.pt"),
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def load_models():
    loaded = {}
    for label, ckpt_path in CHECKPOINTS.items():
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model = build_model(ckpt["arch"], len(ckpt["class_names"]), pretrained=False).to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        loaded[label] = {
            "model": model,
            "img_size": ckpt["img_size"],
            "class_names": ckpt["class_names"],
        }
    return loaded


MODELS = load_models()
EVAL_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def crop_largest_face(pil_img: Image.Image) -> tuple[Image.Image, bool]:
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return pil_img, False

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad = int(0.1 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(rgb.shape[1], x + w + pad), min(rgb.shape[0], y + h + pad)
    return Image.fromarray(rgb[y0:y1, x0:x1]), True


def infer_probs(model, x: torch.Tensor, use_tta: bool) -> np.ndarray:
    with torch.no_grad():
        if not use_tta:
            probs = F.softmax(model(x), dim=1)
        else:
            _, _, h, w = x.shape
            ch, cw = int(round(h * 0.9)), int(round(w * 0.9))
            views = [
                x,
                TF.hflip(x),
                TF.rotate(x, angle=5.0),
                TF.rotate(x, angle=-5.0),
                TF.resize(TF.center_crop(x, [ch, cw]), [h, w], antialias=True),
            ]
            probs = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
    return probs.squeeze(0).cpu().numpy()


def predict(image: Image.Image, auto_crop: bool, use_tta: bool):
    if image is None:
        empty = {}
        return None, empty, empty, empty, empty, "Upload a face image or use your webcam."

    proc_img, face_found = crop_largest_face(image) if auto_crop else (image, False)
    x = EVAL_TF(proc_img).unsqueeze(0).to(DEVICE)

    results = {}
    timings = {}
    avg_probs = None
    class_names = None

    for name, bundle in MODELS.items():
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs = infer_probs(bundle["model"], x, use_tta)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        timings[name] = (time.perf_counter() - t0) * 1000.0

        class_names = bundle["class_names"]
        results[name] = {cls: float(p) for cls, p in zip(class_names, probs)}
        avg_probs = probs if avg_probs is None else avg_probs + probs

    avg_probs = avg_probs / len(MODELS)
    ensemble = {cls: float(p) for cls, p in zip(class_names, avg_probs)}

    crop_note = "Face detected & cropped" if face_found else ("No face box found (used full image)" if auto_crop else "Auto-crop disabled")
    top_ens = max(ensemble, key=ensemble.get)
    summary = (
        f"**Status:** {crop_note} | **Device:** `{DEVICE}` | **TTA:** `{'ON (5-view)' if use_tta else 'OFF'}`\n\n"
        f"**Ensemble Top Prediction:** `{top_ens}` ({ensemble[top_ens] * 100:.1f}%)\n\n"
        + " | ".join(f"**{k}:** {timings[k]:.1f} ms" for k in MODELS)
    )
    return proc_img, results["VGG-13"], results["ResNet-18"], results["EfficientNet-B0"], ensemble, summary


def collect_examples():
    test_root = Path("data/fer2013/test")
    if not test_root.exists():
        return []
    examples = []
    for cls_dir in sorted(test_root.iterdir()):
        if cls_dir.is_dir():
            first_img = next(cls_dir.glob("*"), None)
            if first_img is not None:
                examples.append([str(first_img), False, True])
    return examples


with gr.Blocks(title="FER2013 Facial Expression Recognition Demo") as demo:
    gr.Markdown("# Facial Expression Recognition (FER2013)\nCompare **VGG-13**, **ResNet-18**, **EfficientNet-B0**, and their **3-Model Ensemble** side-by-side.")

    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(sources=["upload", "webcam"], type="pil", label="Input Face / Webcam")
            auto_crop = gr.Checkbox(value=True, label="Auto-detect & crop face (recommended for portraits/webcam)")
            use_tta = gr.Checkbox(value=True, label="Use 5-view Test-Time Augmentation (TTA)")
            run_btn = gr.Button("Predict Expression", variant="primary")
            cropped_out = gr.Image(type="pil", label="Processed Input (sent to models)", height=180)

        with gr.Column(scale=2):
            summary_md = gr.Markdown("Upload an image or click an example below.")
            with gr.Row():
                out_vgg = gr.Label(num_top_classes=7, label="VGG-13")
                out_res = gr.Label(num_top_classes=7, label="ResNet-18")
            with gr.Row():
                out_eff = gr.Label(num_top_classes=7, label="EfficientNet-B0")
                out_ens = gr.Label(num_top_classes=7, label="3-Model Ensemble (Avg)")

    examples = collect_examples()
    if examples:
        gr.Examples(examples=examples, inputs=[img_in, auto_crop, use_tta], label="Sample FER2013 Test Images (1 per emotion)")

    run_btn.click(
        fn=predict,
        inputs=[img_in, auto_crop, use_tta],
        outputs=[cropped_out, out_vgg, out_res, out_eff, out_ens, summary_md],
    )
    img_in.change(
        fn=predict,
        inputs=[img_in, auto_crop, use_tta],
        outputs=[cropped_out, out_vgg, out_res, out_eff, out_ens, summary_md],
    )


if __name__ == "__main__":
    demo.launch()
