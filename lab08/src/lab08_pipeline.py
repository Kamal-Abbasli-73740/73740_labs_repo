import os
import time
import json
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import onnx
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import torch.ao.quantization as tq
except ImportError:
    import torch.quantization as tq

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

torch.set_num_threads(os.cpu_count() or 4)
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")

LAB7_RESULTS = os.path.join("lab07", "results")
LAB8_RESULTS = os.path.join("lab08", "results")
os.makedirs(LAB8_RESULTS, exist_ok=True)


# ---------------------------------------------------------
# Model Definitions (Standard + Quantizable Wrappers)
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
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class QuantizableTeacherCNN(nn.Module):
    def __init__(self, c1=16, c2=32, c3=64, fc_dim=312):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.fc1 = nn.Linear(c3 * 7 * 7, fc_dim)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(fc_dim, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = x.reshape(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)


class StudentCNN(nn.Module):
    def __init__(self, c1=16, c2=32, fc_dim=62):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(c2 * 7 * 7, fc_dim)
        self.fc2 = nn.Linear(fc_dim, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class QuantizableStudentCNN(nn.Module):
    def __init__(self, c1=16, c2=32, fc_dim=62):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(c2 * 7 * 7, fc_dim)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(fc_dim, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def get_model_size_mb(model, filename):
    path = os.path.join(LAB8_RESULTS, filename)
    torch.save(model.state_dict(), path)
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


def apply_static_quantization(q_model, state_dict, calib_loader, backend="fbgemm"):
    q_model.load_state_dict(state_dict)
    q_model.eval()
    q_model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(q_model, inplace=True)
    with torch.no_grad():
        for x, _ in calib_loader:
            _ = q_model(x)
    tq.convert(q_model, inplace=True)
    return q_model


# ---------------------------------------------------------
# Task 1: Manual Symmetric Quantization (8, 4, 2-bit)
# ---------------------------------------------------------
def manual_quant_error(weight_tensor, num_bits, per_channel=False):
    qmax = (2 ** (num_bits - 1)) - 1  # 127 for 8-bit, 7 for 4-bit, 1 for 2-bit
    w = weight_tensor.detach().clone().float()

    if not per_channel:
        scale = w.abs().max() / qmax
        scale = torch.clamp(scale, min=1e-12)
        w_int = torch.clamp(torch.round(w / scale), -qmax, qmax)
        w_hat = w_int * scale
    else:
        # Scale independently along output channel (dim 0)
        flat = w.view(w.size(0), -1)
        scales = flat.abs().max(dim=1)[0] / qmax
        scales = torch.clamp(scales, min=1e-12)
        view_shape = [w.size(0)] + [1] * (w.ndim - 1)
        scales_b = scales.view(*view_shape)
        w_int = torch.clamp(torch.round(w / scales_b), -qmax, qmax)
        w_hat = w_int * scales_b

    mse = torch.mean((w - w_hat) ** 2).item()
    return mse, w_int


# ---------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------
def main():
    supported = [e for e in torch.backends.quantized.supported_engines if e != "none"]
    backend = "fbgemm" if "fbgemm" in supported else ("x86" if "x86" in supported else supported[0])
    torch.backends.quantized.engine = backend
    print(f"Using Quantization Backend: {backend}", flush=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    # 500 random training images for static quantization calibration
    rng = np.random.default_rng(SEED)
    calib_indices = rng.choice(len(train_ds), size=500, replace=False).tolist()
    calib_loader = DataLoader(Subset(train_ds, calib_indices), batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    # Load Lab 7 checkpoints
    teacher_sd = torch.load(os.path.join(LAB7_RESULTS, "teacher_baseline.pt"), map_location="cpu", weights_only=True)
    struct50_sd = torch.load(os.path.join(LAB7_RESULTS, "struct50_dense.pt"), map_location="cpu", weights_only=True)
    student_dist_sd = torch.load(os.path.join(LAB7_RESULTS, "student_distilled.pt"), map_location="cpu", weights_only=True)

    teacher = TeacherCNN()
    teacher.load_state_dict(teacher_sd)
    teacher.eval()

    base_acc = evaluate(teacher, test_loader)
    base_size = get_model_size_mb(teacher, "baseline_fp32.pt")
    base_lat = measure_latency_ms(teacher)

    # -----------------------------------------------------
    # Task 1: Manual Tensor Quantization (8, 4, 2-bit)
    # -----------------------------------------------------
    print("\n=== Task 1: Manual Symmetric Quantization (conv2.weight) ===", flush=True)
    sample_w = teacher.conv2.weight
    manual_results = {}
    for bits in [8, 4, 2]:
        mse_tensor, _ = manual_quant_error(sample_w, bits, per_channel=False)
        mse_chan, _ = manual_quant_error(sample_w, bits, per_channel=True)
        manual_results[f"{bits}bit"] = {
            "per_tensor_mse": mse_tensor,
            "per_channel_mse": mse_chan,
        }
        print(
            f"{bits}-bit (qmax={(2**(bits-1))-1:3d}) -> "
            f"Per-Tensor MSE: {mse_tensor:.8f} | Per-Channel MSE: {mse_chan:.8f}",
            flush=True,
        )

    # -----------------------------------------------------
    # Task 2: Post-Training Dynamic Quantization
    # -----------------------------------------------------
    print("\n=== Task 2: Post-Training Dynamic Quantization ===", flush=True)
    teacher_dyn = tq.quantize_dynamic(teacher, {nn.Linear}, dtype=torch.qint8)
    dyn_acc = evaluate(teacher_dyn, test_loader)
    dyn_size = get_model_size_mb(teacher_dyn, "teacher_dynamic_int8.pt")
    dyn_lat = measure_latency_ms(teacher_dyn)
    print(f"Dynamic INT8 (backend={backend}) -> Acc: {dyn_acc}% | Size: {dyn_size} MB | Latency: {dyn_lat} ms", flush=True)

    # -----------------------------------------------------
    # Task 3: Post-Training Static Quantization (500 calib imgs)
    # -----------------------------------------------------
    print("\n=== Task 3: Post-Training Static Quantization (500 Calibration Images) ===", flush=True)
    teacher_stat = apply_static_quantization(QuantizableTeacherCNN(), teacher_sd, calib_loader, backend=backend)
    stat_acc = evaluate(teacher_stat, test_loader)
    stat_size = get_model_size_mb(teacher_stat, "teacher_static_int8.pt")
    stat_lat = measure_latency_ms(teacher_stat)
    print(f"Static INT8  (backend={backend}) -> Acc: {stat_acc}% | Size: {stat_size} MB | Latency: {stat_lat} ms", flush=True)

    # -----------------------------------------------------
    # Task 4: ONNX Export, Numerical Check (<1e-4) & Latency
    # -----------------------------------------------------
    print("\n=== Task 4: ONNX Export & ONNX Runtime Validation ===", flush=True)
    onnx_path = os.path.join(LAB8_RESULTS, "teacher_baseline.onnx")
    dummy_in = torch.randn(1, 1, 28, 28)
    try:
        torch.onnx.export(
            teacher,
            dummy_in,
            onnx_path,
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            teacher,
            dummy_in,
            onnx_path,
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
        )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    test_sample = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        pt_out = teacher(test_sample).numpy()
    ort_out = ort_sess.run(None, {"input": test_sample.numpy()})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    within_tol = max_diff < 1e-4

    # Measure ONNX Runtime single-image latency
    ort_dummy = {"input": dummy_in.numpy()}
    for _ in range(40):
        _ = ort_sess.run(None, ort_dummy)
    t0 = time.perf_counter()
    for _ in range(250):
        _ = ort_sess.run(None, ort_dummy)
    ort_lat = round((time.perf_counter() - t0) / 250 * 1000.0, 3)
    onnx_size = round(os.path.getsize(onnx_path) / (1024 * 1024), 3)

    print(f"ONNX Max Abs Diff vs PyTorch: {max_diff:.2e} (Within 1e-4: {within_tol})", flush=True)
    print(f"ONNX Runtime Latency: {ort_lat} ms (vs PyTorch FP32: {base_lat} ms) | ONNX Size: {onnx_size} MB", flush=True)

    # -----------------------------------------------------
    # Task 5: Combined Variants (Pruned + Quant, Distilled + Quant)
    # -----------------------------------------------------
    print("\n=== Task 5: All Variants Comparison ===", flush=True)
    # Pruned FP32 (Structured 50% from Lab 7)
    c1_p = struct50_sd["conv1.weight"].shape[0]
    c2_p = struct50_sd["conv2.weight"].shape[0]
    c3_p = struct50_sd["conv3.weight"].shape[0]
    fc_p = struct50_sd["fc1.weight"].shape[0]

    pruned_fp32 = TeacherCNN(c1=c1_p, c2=c2_p, c3=c3_p, fc_dim=fc_p)
    pruned_fp32.load_state_dict(struct50_sd)
    pruned_fp32.eval()
    pruned_acc = evaluate(pruned_fp32, test_loader)
    pruned_size = get_model_size_mb(pruned_fp32, "pruned50_fp32.pt")
    pruned_lat = measure_latency_ms(pruned_fp32)

    # Pruned + Static INT8
    pruned_quant = apply_static_quantization(
        QuantizableTeacherCNN(c1=c1_p, c2=c2_p, c3=c3_p, fc_dim=fc_p),
        struct50_sd,
        calib_loader,
        backend=backend,
    )
    pq_acc = evaluate(pruned_quant, test_loader)
    pq_size = get_model_size_mb(pruned_quant, "pruned50_static_int8.pt")
    pq_lat = measure_latency_ms(pruned_quant)

    # Distilled FP32 (Student ~100k from Lab 7)
    dist_fp32 = StudentCNN()
    dist_fp32.load_state_dict(student_dist_sd)
    dist_fp32.eval()
    dist_acc = evaluate(dist_fp32, test_loader)
    dist_size = get_model_size_mb(dist_fp32, "distilled_fp32.pt")
    dist_lat = measure_latency_ms(dist_fp32)

    # Distilled + Static INT8
    dist_quant = apply_static_quantization(
        QuantizableStudentCNN(),
        student_dist_sd,
        calib_loader,
        backend=backend,
    )
    dq_acc = evaluate(dist_quant, test_loader)
    dq_size = get_model_size_mb(dist_quant, "distilled_static_int8.pt")
    dq_lat = measure_latency_ms(dist_quant)

    variants = [
        {"name": "Baseline FP32", "acc": base_acc, "size_mb": base_size, "latency_ms": base_lat},
        {"name": "Pruned FP32 (50%)", "acc": pruned_acc, "size_mb": pruned_size, "latency_ms": pruned_lat},
        {"name": "Distilled FP32 (100k)", "acc": dist_acc, "size_mb": dist_size, "latency_ms": dist_lat},
        {"name": "Dynamic Quant INT8", "acc": dyn_acc, "size_mb": dyn_size, "latency_ms": dyn_lat},
        {"name": "Static Quant INT8", "acc": stat_acc, "size_mb": stat_size, "latency_ms": stat_lat},
        {"name": "Pruned + Static INT8", "acc": pq_acc, "size_mb": pq_size, "latency_ms": pq_lat},
        {"name": "Distilled + Static INT8", "acc": dq_acc, "size_mb": dq_size, "latency_ms": dq_lat},
    ]

    for v in variants:
        print(f"{v['name']:24s} -> Acc: {v['acc']:5.2f}% | Size: {v['size_mb']:5.3f} MB | Latency: {v['latency_ms']:5.3f} ms", flush=True)

    # Plot Accuracy vs Latency and Accuracy vs Size
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#17becf", "#e377c2"]

    for idx, v in enumerate(variants):
        axes[0].scatter(v["latency_ms"], v["acc"], color=colors[idx], s=90, zorder=3)
        axes[0].annotate(v["name"], (v["latency_ms"], v["acc"]), textcoords="offset points", xytext=(5, 4), fontsize=8)

        axes[1].scatter(v["size_mb"], v["acc"], color=colors[idx], s=90, zorder=3)
        axes[1].annotate(v["name"], (v["size_mb"], v["acc"]), textcoords="offset points", xytext=(5, 4), fontsize=8)

    axes[0].set_title("Accuracy vs. CPU Latency (Batch=1)")
    axes[0].set_xlabel("CPU Latency (ms) [Lower is faster]")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Accuracy vs. Model Size on Disk")
    axes[1].set_xlabel("File Size (MB) [Lower is smaller]")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(LAB8_RESULTS, "quantization_tradeoffs.png"), dpi=150)
    plt.close()

    summary = {
        "backend": backend,
        "manual_quantization_conv2": manual_results,
        "onnx_validation": {
            "max_abs_diff": max_diff,
            "within_1e_4": within_tol,
            "ort_latency_ms": ort_lat,
            "pytorch_latency_ms": base_lat,
            "onnx_size_mb": onnx_size,
        },
        "variants": variants,
    }
    with open(os.path.join(LAB8_RESULTS, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nALL DONE! Saved results and plot to lab08/results/", flush=True)


if __name__ == "__main__":
    main()