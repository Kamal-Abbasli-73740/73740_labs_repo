import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms

torch.set_num_threads(os.cpu_count() or 4)
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")

CLASSES = ["Forehand", "Backhand", "Serve", "Ready_Idle"]
DATA_DIR = os.path.join("data", "tennis_shots")
RESULTS_DIR = os.path.join("project", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------
# 1. Lab 4-Style Data Pipeline (128x128 RGB, 70/15/15 Split)
# ---------------------------------------------------------
class SyntheticTennisDataset(Dataset):
    """Fallback RGB dataset simulating 4 tennis shot classes (128x128)."""
    def __init__(self, num_samples=480, img_size=128, transform=None):
        self.num_samples = num_samples
        self.img_size = img_size
        self.transform = transform
        rng = np.random.default_rng(SEED)

        self.images = []
        self.labels = []
        for i in range(num_samples):
            label = i % len(CLASSES)
            # Base court-green background with slight lighting jitter
            img = rng.normal(loc=0.25, scale=0.06, size=(3, img_size, img_size)).astype(np.float32)
            img[1] += 0.25  # green court tint

            # Distinct spatial/color stroke signatures per class
            if label == 0:      # Forehand: right-side swing arc
                img[0, 35:95, 70:110] += 0.55
            elif label == 1:    # Backhand: left-side swing arc
                img[2, 35:95, 18:58] += 0.55
            elif label == 2:    # Serve: high overhead reach
                img[0, 10:45, 48:80] += 0.50
                img[2, 10:45, 48:80] += 0.50
            else:               # Ready_Idle: centered low stance
                img[:, 55:105, 44:84] += 0.40

            img = np.clip(img, 0.0, 1.0)
            self.images.append(torch.from_numpy(img))
            self.labels.append(label)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = self.images[idx]
        y = self.labels[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def build_dataloaders(batch_size=32):
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if os.path.isdir(DATA_DIR) and len(os.listdir(DATA_DIR)) >= 2:
        disk_tf = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        full_ds = datasets.ImageFolder(root=DATA_DIR, transform=disk_tf)
        source = "kaggle_imagefolder"
    else:
        full_ds = SyntheticTennisDataset(num_samples=480, img_size=128)
        source = "synthetic_tennis_fallback"

    n_total = len(full_ds)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val

    gen = torch.Generator().manual_seed(SEED)
    train_sub, val_sub, test_sub = random_split(full_ds, [n_train, n_val, n_test], generator=gen)

    if source == "synthetic_tennis_fallback":
        # Wrap subsets with normalization transforms
        class TransformedSubset(Dataset):
            def __init__(self, subset, tf):
                self.subset = subset
                self.tf = tf
            def __len__(self):
                return len(self.subset)
            def __getitem__(self, i):
                x, y = self.subset[i]
                return self.tf(x), y

        train_sub = TransformedSubset(train_sub, train_tf)
        val_sub = TransformedSubset(val_sub, eval_tf)
        test_sub = TransformedSubset(test_sub, eval_tf)

    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_sub, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, source, (n_train, n_val, n_test)


# ---------------------------------------------------------
# 2. Lightweight Baseline CNN (Target: <= 5 MB, <= 50 ms)
# ---------------------------------------------------------
class TennisShotCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.adapool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))      # 128 -> 64
        x = self.pool(F.relu(self.conv2(x)))      # 64 -> 32
        x = self.pool(F.relu(self.conv3(x)))      # 32 -> 16
        x = self.adapool(F.relu(self.conv4(x)))   # 16 -> 4
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return round(100.0 * correct / max(1, total), 2)


def measure_latency_ms(model, warmup=30, runs=200):
    model.eval()
    dummy = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        elapsed = (time.perf_counter() - t0) / runs * 1000.0
    return round(elapsed, 3)


def main():
    train_loader, val_loader, test_loader, source, splits = build_dataloaders(batch_size=32)
    model = TennisShotCNN(num_classes=len(CLASSES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 6
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        val_acc = evaluate(model, val_loader)
        print(f"Epoch {ep}/{epochs} -> Val Accuracy: {val_acc}%", flush=True)

    test_acc = evaluate(model, test_loader)
    params = sum(p.numel() for p in model.parameters())

    model_path = os.path.join(RESULTS_DIR, "baseline_cnn.pt")
    torch.save(model.state_dict(), model_path)
    size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 3)
    latency_ms = measure_latency_ms(model)

    metrics = {
        "project": "Offline Tennis Shot Classification on CPU",
        "student_id": "73740",
        "data_source": source,
        "splits_train_val_test": list(splits),
        "classes": CLASSES,
        "input_shape": [1, 3, 128, 128],
        "epochs": epochs,
        "parameters": params,
        "test_accuracy_pct": test_acc,
        "model_size_mb": size_mb,
        "cpu_latency_ms": latency_ms,
        "meets_proposal_constraints": {
            "size_under_5mb": size_mb <= 5.0,
            "latency_under_50ms": latency_ms <= 50.0,
        },
    }

    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nProject Baseline Saved -> Params: {params:,} | Test Acc: {test_acc}% | Size: {size_mb} MB | Latency: {latency_ms} ms")


if __name__ == "__main__":
    main()