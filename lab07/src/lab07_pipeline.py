import os
import time
import json
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use all CPU cores and fix seed
torch.set_num_threads(os.cpu_count() or 4)
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")

RESULTS_DIR = os.path.join("lab07", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------
# Models: ~1M Teacher CNN (CPU-friendly) and ~100k Student CNN
# ---------------------------------------------------------
class TeacherCNN(nn.Module):
    def __init__(self, c1=16, c2=32, c3=64, fc_dim=312):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(c3 * 7 * 7, fc_dim)
        self.fc2 = nn.Linear(fc_dim, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))   # 14 -> 7
        x = F.relu(self.conv3(x))              # 7 x 7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class StudentCNN(nn.Module):
    def __init__(self, c1=16, c2=32, fc_dim=62):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(c2 * 7 * 7, fc_dim)
        self.fc2 = nn.Linear(fc_dim, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))   # 14 -> 7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero_params(model):
    return sum(int((p != 0).sum().item()) for p in model.parameters())


def get_dense_size_mb(model, filename="temp_dense.pt"):
    path = os.path.join(RESULTS_DIR, filename)
    torch.save(model.state_dict(), path)
    return round(os.path.getsize(path) / (1024 * 1024), 3)


def get_sparse_size_mb(model, filename="temp_sparse.pt"):
    path = os.path.join(RESULTS_DIR, filename)
    sparse_dict = {}
    for k, v in model.state_dict().items():
        if v.ndim >= 2:
            sparse_dict[k] = v.to_sparse()
        else:
            sparse_dict[k] = v
    torch.save(sparse_dict, path)
    return round(os.path.getsize(path) / (1024 * 1024), 3)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return round(100.0 * correct / total, 2)


def measure_latency_ms(model, warmup=40, runs=250):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        elapsed = (time.perf_counter() - start) / runs * 1000.0
    return round(elapsed, 3)


def train_standard(model, train_loader, epochs=4, lr=1e-3, masks=None, tag=""):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            if masks is not None:
                with torch.no_grad():
                    for name, module in model.named_modules():
                        if name in masks:
                            module.weight.mul_(masks[name])
        if tag:
            print(f"  [{tag}] Epoch {ep}/{epochs} done ({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------
# Pruning Helpers
# ---------------------------------------------------------
def create_unstructured_masks(model, sparsity, mode="global"):
    masks = {}
    prunable = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]
    if sparsity <= 0.0:
        for name, module in prunable:
            masks[name] = torch.ones_like(module.weight)
        return masks

    if mode == "global":
        all_weights = torch.cat([m.weight.detach().abs().view(-1) for _, m in prunable])
        thresh = torch.quantile(all_weights, sparsity)
        for name, module in prunable:
            masks[name] = (module.weight.detach().abs() >= thresh).float()
    else:
        for name, module in prunable:
            w_abs = module.weight.detach().abs().view(-1)
            thresh = torch.quantile(w_abs, sparsity)
            masks[name] = (module.weight.detach().abs() >= thresh).float()

    with torch.no_grad():
        for name, module in prunable:
            module.weight.mul_(masks[name])
    return masks


def build_structured_pruned_teacher(trained_teacher, prune_ratio):
    if prune_ratio <= 0.0:
        return copy.deepcopy(trained_teacher)

    def get_keep_indices(conv_layer):
        w = conv_layer.weight.detach()
        l2_norms = torch.norm(w.view(w.size(0), -1), p=2, dim=1)
        keep_count = max(1, int(round(w.size(0) * (1.0 - prune_ratio))))
        _, top_idx = torch.topk(l2_norms, k=keep_count, largest=True)
        return torch.sort(top_idx)[0]

    keep1 = get_keep_indices(trained_teacher.conv1)
    keep2 = get_keep_indices(trained_teacher.conv2)
    keep3 = get_keep_indices(trained_teacher.conv3)

    pruned_model = TeacherCNN(
        c1=len(keep1),
        c2=len(keep2),
        c3=len(keep3),
        fc_dim=trained_teacher.fc1.out_features,
    )

    with torch.no_grad():
        pruned_model.conv1.weight.copy_(trained_teacher.conv1.weight[keep1])
        pruned_model.conv1.bias.copy_(trained_teacher.conv1.bias[keep1])

        pruned_model.conv2.weight.copy_(trained_teacher.conv2.weight[keep2][:, keep1])
        pruned_model.conv2.bias.copy_(trained_teacher.conv2.bias[keep2])

        pruned_model.conv3.weight.copy_(trained_teacher.conv3.weight[keep3][:, keep2])
        pruned_model.conv3.bias.copy_(trained_teacher.conv3.bias[keep3])

        fc_cols = [int(c) * 49 + i for c in keep3 for i in range(49)]
        pruned_model.fc1.weight.copy_(trained_teacher.fc1.weight[:, fc_cols])
        pruned_model.fc1.bias.copy_(trained_teacher.fc1.bias)

        pruned_model.fc2.weight.copy_(trained_teacher.fc2.weight)
        pruned_model.fc2.bias.copy_(trained_teacher.fc2.bias)

    return pruned_model


# ---------------------------------------------------------
# Knowledge Distillation
# ---------------------------------------------------------
def train_distilled_student(student, teacher, train_loader, epochs=5, lr=1e-3, T=4.0, alpha=0.5):
    teacher.eval()
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        student.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            student_logits = student(x)
            with torch.no_grad():
                teacher_logits = teacher(x)

            ce_loss = F.cross_entropy(student_logits, y)
            kl_loss = F.kl_div(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
                reduction="batchmean",
            )
            loss = alpha * ce_loss + (1.0 - alpha) * (T ** 2) * kl_loss
            loss.backward()
            optimizer.step()
        print(f"  [Distilled Student] Epoch {ep}/{epochs} done ({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------
def main():
    total_start = time.perf_counter()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=0)

    # 1. Oversized Baseline (~1M params)
    print("\n=== Task 1: Training Oversized Baseline Teacher (~1M params) ===", flush=True)
    teacher = TeacherCNN()
    train_standard(teacher, train_loader, epochs=4, lr=1.5e-3, tag="Teacher")
    base_acc = evaluate(teacher, test_loader)
    base_params = count_params(teacher)
    base_size = get_dense_size_mb(teacher, "teacher_baseline.pt")
    base_lat = measure_latency_ms(teacher)
    print(f"Baseline -> Params: {base_params:,} | Acc: {base_acc}% | Size: {base_size} MB | Latency: {base_lat} ms", flush=True)

    # 2. Magnitude Pruning (Global, Layer-wise, Structured)
    print("\n=== Task 2: Running Pruning Experiments (3 fine-tune epochs each) ===", flush=True)
    sparsities = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95]
    global_accs = []
    layer_accs = []
    saved_unstructured = {}

    for s in sparsities:
        if s == 0.0:
            global_accs.append(base_acc)
            layer_accs.append(base_acc)
            print(f"Sparsity  0% -> Global Acc: {base_acc}% | Layer-wise Acc: {base_acc}%", flush=True)
            continue

        m_glob = copy.deepcopy(teacher)
        masks_g = create_unstructured_masks(m_glob, s, mode="global")
        train_standard(m_glob, train_loader, epochs=3, lr=8e-4, masks=masks_g)
        acc_g = evaluate(m_glob, test_loader)
        global_accs.append(acc_g)

        m_lay = copy.deepcopy(teacher)
        masks_l = create_unstructured_masks(m_lay, s, mode="layer")
        train_standard(m_lay, train_loader, epochs=3, lr=8e-4, masks=masks_l)
        acc_l = evaluate(m_lay, test_loader)
        layer_accs.append(acc_l)

        if s in (0.90, 0.95):
            saved_unstructured[s] = m_glob

        print(f"Sparsity {int(s*100):2d}% -> Global Acc: {acc_g}% | Layer-wise Acc: {acc_l}%", flush=True)

    struct_ratios = [0.0, 0.10, 0.25, 0.50]
    struct_accs = []
    saved_structured = {}
    for r in struct_ratios:
        if r == 0.0:
            struct_accs.append(base_acc)
            print(f"Structured Filter Removal  0% -> Acc: {base_acc}%", flush=True)
            continue
        m_struct = build_structured_pruned_teacher(teacher, r)
        train_standard(m_struct, train_loader, epochs=3, lr=8e-4)
        acc_s = evaluate(m_struct, test_loader)
        struct_accs.append(acc_s)
        saved_structured[r] = m_struct
        print(f"Structured Filter Removal {int(r*100):2d}% -> Params: {count_params(m_struct):,} | Acc: {acc_s}%", flush=True)

    # Save Sparsity Curves Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot([s * 100 for s in sparsities], global_accs, marker="o", label="Global Magnitude")
    axes[0].plot([s * 100 for s in sparsities], layer_accs, marker="s", label="Layer-wise Magnitude")
    axes[0].set_title("Unstructured Pruning: Accuracy vs. Sparsity")
    axes[0].set_xlabel("Sparsity (%)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot([r * 100 for r in struct_ratios], struct_accs, marker="^", color="darkgreen", label="Structured L2 Filter Pruning")
    axes[1].set_title("Structured Pruning: Accuracy vs. Filter Removal")
    axes[1].set_xlabel("Filters Removed (%)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "sparsity_curves.png"), dpi=150)
    plt.close()

    # 3. Latency & Dense vs Sparse Storage Check
    print("\n=== Task 3: Latency & Dense vs Sparse Storage Analysis ===", flush=True)
    u90 = saved_unstructured[0.90]
    u95 = saved_unstructured[0.95]
    s25 = saved_structured[0.25]
    s50 = saved_structured[0.50]

    u90_dense = get_dense_size_mb(u90, "unstruct90_dense.pt")
    u90_sparse = get_sparse_size_mb(u90, "unstruct90_sparse.pt")
    u90_lat = measure_latency_ms(u90)

    u95_dense = get_dense_size_mb(u95, "unstruct95_dense.pt")
    u95_sparse = get_sparse_size_mb(u95, "unstruct95_sparse.pt")
    u95_lat = measure_latency_ms(u95)

    s25_size = get_dense_size_mb(s25, "struct25_dense.pt")
    s25_lat = measure_latency_ms(s25)

    s50_size = get_dense_size_mb(s50, "struct50_dense.pt")
    s50_lat = measure_latency_ms(s50)

    print(f"Unstructured 90% -> Dense: {u90_dense} MB | Sparse: {u90_sparse} MB | CPU Latency: {u90_lat} ms", flush=True)
    print(f"Unstructured 95% -> Dense: {u95_dense} MB | Sparse: {u95_sparse} MB | CPU Latency: {u95_lat} ms", flush=True)
    print(f"Structured   25% -> Dense: {s25_size} MB | Params: {count_params(s25):,} | CPU Latency: {s25_lat} ms", flush=True)
    print(f"Structured   50% -> Dense: {s50_size} MB | Params: {count_params(s50):,} | CPU Latency: {s50_lat} ms", flush=True)

    # 4. Knowledge Distillation (~100k Student)
    print("\n=== Task 4: Knowledge Distillation (Plain vs Distilled Student) ===", flush=True)
    torch.manual_seed(SEED)
    student_plain = StudentCNN()
    train_standard(student_plain, train_loader, epochs=5, lr=1.5e-3, tag="Plain Student")
    plain_acc = evaluate(student_plain, test_loader)
    plain_params = count_params(student_plain)
    plain_size = get_dense_size_mb(student_plain, "student_plain.pt")
    plain_lat = measure_latency_ms(student_plain)

    torch.manual_seed(SEED)
    student_distilled = StudentCNN()
    train_distilled_student(student_distilled, teacher, train_loader, epochs=5, lr=1.5e-3, T=4.0, alpha=0.5)
    dist_acc = evaluate(student_distilled, test_loader)
    dist_size = get_dense_size_mb(student_distilled, "student_distilled.pt")
    dist_lat = measure_latency_ms(student_distilled)

    print(f"Plain Student     -> Params: {plain_params:,} | Acc: {plain_acc}% | Size: {plain_size} MB | Latency: {plain_lat} ms", flush=True)
    print(f"Distilled Student -> Params: {plain_params:,} | Acc: {dist_acc}% | Size: {dist_size} MB | Latency: {dist_lat} ms", flush=True)

    summary = {
        "baseline": {"params": base_params, "acc": base_acc, "dense_mb": base_size, "latency_ms": base_lat},
        "sparsities": sparsities,
        "global_accs": global_accs,
        "layer_accs": layer_accs,
        "struct_ratios": struct_ratios,
        "struct_accs": struct_accs,
        "unstructured_90": {
            "nonzero_params": count_nonzero_params(u90),
            "acc": global_accs[4],
            "dense_mb": u90_dense,
            "sparse_mb": u90_sparse,
            "latency_ms": u90_lat,
        },
        "unstructured_95": {
            "nonzero_params": count_nonzero_params(u95),
            "acc": global_accs[5],
            "dense_mb": u95_dense,
            "sparse_mb": u95_sparse,
            "latency_ms": u95_lat,
        },
        "structured_25": {
            "params": count_params(s25),
            "acc": struct_accs[2],
            "dense_mb": s25_size,
            "latency_ms": s25_lat,
        },
        "structured_50": {
            "params": count_params(s50),
            "acc": struct_accs[3],
            "dense_mb": s50_size,
            "latency_ms": s50_lat,
        },
        "student_plain": {"params": plain_params, "acc": plain_acc, "dense_mb": plain_size, "latency_ms": plain_lat},
        "student_distilled": {"params": plain_params, "acc": dist_acc, "dense_mb": dist_size, "latency_ms": dist_lat},
    }
    with open(os.path.join(RESULTS_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL DONE in {time.perf_counter() - total_start:.1f}s! Saved to lab07/results/", flush=True)


if __name__ == "__main__":
    main()