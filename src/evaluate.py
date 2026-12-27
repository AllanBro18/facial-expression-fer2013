"""Evaluate a checkpoint on the test set (standard + 5-view TTA), save reports, and plot curves."""

import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def predict_tta(model, x):
    """Average softmax probabilities across 5 views: orig, hflip, +5 deg, -5 deg, 90% center crop."""
    _, _, h, w = x.shape
    crop_h, crop_w = int(round(h * 0.9)), int(round(w * 0.9))
    views = [
        x,
        TF.hflip(x),
        TF.rotate(x, angle=5.0),
        TF.rotate(x, angle=-5.0),
        TF.resize(TF.center_crop(x, [crop_h, crop_w]), [h, w], antialias=True),
    ]
    probs = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
    return probs.argmax(dim=1)


def measure_inference_ms(model, img_size, device, warmup=20, iters=100):
    """Measure average single-image inference latency (ms) on the target device."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def _save_report_and_cm(y_true, y_pred, class_names, out_dir, suffix):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    report_txt = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    print(f"\n--- Test Results ({suffix}) ---")
    print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}")
    print(report_txt)

    (out_dir / f"classification_report_{suffix}.txt").write_text(
        f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}\n\n{report_txt}",
        encoding="utf-8",
    )
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    pd.DataFrame(report_dict).transpose().to_csv(out_dir / f"classification_report_{suffix}.csv")

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Normalized Confusion Matrix ({suffix})")
    plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{suffix}.png", dpi=150)
    plt.close()


def plot_training_curves(history, warmup_epochs, out_dir, arch):
    """Plot train/val loss and accuracy curves with Stage 1 -> Stage 2 boundary."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", label="Stage 1 → 2")
    ax1.set_title(f"{arch} Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", label="Stage 1 → 2")
    ax2.set_title(f"{arch} Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(Path(out_dir) / f"training_curves_{arch}.png", dpi=150)
    plt.close()


def run_evaluation(model, test_loader, class_names, out_dir, arch, device, img_size=224):
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_pred_std, y_pred_tta = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            y_pred_std.extend(model(x).argmax(dim=1).cpu().tolist())
            y_pred_tta.extend(predict_tta(model, x).cpu().tolist())
            y_true.extend(y.tolist())

    total_params = sum(p.numel() for p in model.parameters())
    inf_ms = measure_inference_ms(model, img_size, device)
    print(f"\nModel: {arch} | Params: {total_params:,} | Single-image inference: {inf_ms:.2f} ms ({device})")

    _save_report_and_cm(y_true, y_pred_std, class_names, out_dir, f"{arch}_std")
    _save_report_and_cm(y_true, y_pred_tta, class_names, out_dir, f"{arch}_tta")
    print(f"Saved reports and confusion matrices to {out_dir}")


def main():
    from src.dataset import get_dataloaders
    from src.train import build_model

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="outputs/best_resnet18.pt")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch, img_size, class_names = ckpt["arch"], ckpt["img_size"], ckpt["class_names"]
    run_name = ckpt.get("run_name", arch)

    _, _, test_loader, _, _ = get_dataloaders(img_size=img_size, batch_size=args.batch_size)
    model = build_model(arch, len(class_names), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])

    run_evaluation(model, test_loader, class_names, Path(args.checkpoint).parent, run_name, device, img_size=img_size)


if __name__ == "__main__":
    main()
