"""Two-stage FER2013 training script following hyperparameter_spec.md."""

import argparse
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm

from src.dataset import get_dataloaders
from src.evaluate import plot_training_curves, run_evaluation

STAGE2_LRS = {
    "resnet18": (1e-4, 5e-4),
    "efficientnet_b0": (5e-5, 3e-4),
    "vgg13": (5e-5, 3e-4),
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(arch="resnet18", num_classes=7, pretrained=True):
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, num_classes))
        return model
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(1280, num_classes))
        return model
    if arch == "vgg13":
        model = models.vgg13(weights=models.VGG13_Weights.DEFAULT if pretrained else None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported arch: {arch}")


def get_head_module(model, arch):
    return model.fc if arch == "resnet18" else model.classifier


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for x, y in tqdm(loader, leave=False, disable=not is_train):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0", "vgg13"])
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--stage2-opt", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--use-class-weights", action="store_true")
    p.add_argument("--tag", default="", help="Optional suffix for saving ablation outputs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Loading dataset into RAM...")
    train_loader, val_loader, test_loader, class_names, class_weights = get_dataloaders(
        img_size=args.img_size, batch_size=args.batch_size
    )

    print(f"Building {args.arch} (ImageNet-1K pretrained)...")
    model = build_model(args.arch, len(class_names), pretrained=True).to(device)
    weight_tensor = class_weights.to(device) if args.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    run_name = f"{args.arch}_{args.tag}" if args.tag else args.arch
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    ckpt_path = out_dir / f"best_{run_name}.pt"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    def log_and_checkpoint(epoch_label, tr_loss, tr_acc, va_loss, va_acc):
        nonlocal best_val_acc
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(
                {"model_state": model.state_dict(), "arch": args.arch, "run_name": run_name, "img_size": args.img_size, "class_names": class_names},
                ckpt_path,
            )
        print(f"{epoch_label} | Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | Val Loss: {va_loss:.4f} Acc: {va_acc:.4f}")

    # Stage 1: Head Warm-up (Backbone Frozen)
    print(f"\n--- Stage 1: Head Warm-up ({args.warmup_epochs} epochs) ---")
    for param in model.parameters():
        param.requires_grad = False
    head = get_head_module(model, args.arch)
    for param in head.parameters():
        param.requires_grad = True

    opt_s1 = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, args.warmup_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, opt_s1, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        log_and_checkpoint(f"S1 {epoch:02d}/{args.warmup_epochs}", tr_loss, tr_acc, va_loss, va_acc)

    # Stage 2: Full Fine-Tuning (All Layers Unfrozen)
    print(f"\n--- Stage 2: Full Fine-Tuning (max {args.epochs} epochs, patience={args.patience}) ---")
    for param in model.parameters():
        param.requires_grad = True

    head_param_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]
    head_params = list(head.parameters())

    if args.stage2_opt == "sgd":
        opt_s2 = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, nesterov=True, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_s2, mode="max", factor=0.5, patience=5, min_lr=1e-6)
    else:
        bb_lr, hd_lr = STAGE2_LRS[args.arch]
        opt_s2 = torch.optim.AdamW(
            [{"params": backbone_params, "lr": bb_lr}, {"params": head_params, "lr": hd_lr}],
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_s2, mode="max", factor=0.5, patience=4, min_lr=1e-6)

    no_improve = 0
    best_s2_acc = best_val_acc
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, opt_s2, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        log_and_checkpoint(f"S2 {epoch:02d}/{args.epochs}", tr_loss, tr_acc, va_loss, va_acc)
        scheduler.step(va_acc)

        if va_acc > best_s2_acc:
            best_s2_acc = va_acc
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping triggered after {epoch} Stage-2 epochs (best Val Acc: {best_val_acc:.4f}).")
                break

    plot_training_curves(history, args.warmup_epochs, out_dir, run_name)
    print(f"Best Val Acc: {best_val_acc:.4f} (saved to {ckpt_path})")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    run_evaluation(model, test_loader, class_names, out_dir, run_name, device, img_size=args.img_size)


if __name__ == "__main__":
    main()
