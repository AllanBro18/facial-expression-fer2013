"""Dataset loading from train/val/test folders with spec-compliant augmentations."""

from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm


class InMemoryDataset(Dataset):
    def __init__(self, samples, transform, desc="Loading"):
        self.transform = transform
        self.targets = [label for _, label in samples]
        self.images = [Image.open(p).convert("L") for p, _ in tqdm(samples, desc=desc, leave=False)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.transform(self.images[idx]), self.targets[idx]


def get_dataloaders(data_dir="data/fer2013", img_size=224, batch_size=64, num_workers=0):
    base_tf = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
    ]
    norm_tf = [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    train_tf = transforms.Compose([
        *base_tf,
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        *norm_tf,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([*base_tf, *norm_tf])

    root = Path(data_dir)
    raw_train = datasets.ImageFolder(root / "train")
    class_names = raw_train.classes

    pin = torch.cuda.is_available()
    train_ds = InMemoryDataset(raw_train.samples, train_tf, desc="Loading train")
    val_ds = InMemoryDataset(datasets.ImageFolder(root / "val").samples, eval_tf, desc="Loading val")
    test_ds = InMemoryDataset(datasets.ImageFolder(root / "test").samples, eval_tf, desc="Loading test")

    loader_kw = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": pin}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=np.array(train_ds.targets))
    class_weights = torch.clamp(torch.tensor(weights, dtype=torch.float32), max=4.0)

    return train_loader, val_loader, test_loader, class_names, class_weights
