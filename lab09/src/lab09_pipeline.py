import os
import time
import json
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import onnxruntime as ort
from codecarbon import OfflineEmissionsTracker
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")

LAB8_RESULTS = os.path.join("lab08", "results")
LAB9_RESULTS = os.path.join("lab09", "results")
os.makedirs(LAB9_RESULTS, exist_ok=True)

# AMD Ryzen 5 5500U published/theoretical peaks (6 cores / 12 threads, DDR4-3200 dual-channel)
CPU_NAME = "AMD Ryzen 5 5500U"
PEAK_GFLOPS = 652.8       # 6 cores * 3.4 GHz boost * 32 FP32 FLOPs/cycle
PEAK_BW_GBS = 51.2        # Dual-channel DDR4-3200 (2 * 3200 MT/s * 8 bytes)
RIDGE_POINT = PEAK_GFLOPS / PEAK_BW_GBS  # ~12.75 FLOPs/Byte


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


def load_trained_teacher():
    model = TeacherCNN()
    ckpt_path = os.path.join(LAB8_RESULTS, "baseline_fp32.pt")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model


def main():
    max_threads = os.cpu_count() or 12
    torch.set_num_threads(max_threads)

    # ---------------------------------------------------------
    # Task 2: Single-Sample Latency Percentiles & Cold-Start
    # ---------------------------------------------------------
    print("\n=== Task 2: Single-Sample Latency (Warm-up=10, Reps=100) ===", flush=True)
    model = load_trained_teacher()
    torch.manual_seed(SEED)
    x_single = torch.randn(1, 1, 28, 28)

    # Record cold-start on the very first uncached inference
    with torch.no_grad():
        t0 = time.perf_counter()
        _ = model(x_single)
        cold_start_ms = (time.perf_counter() - t0) * 1000.0

        # 10 warm-up runs
        for _ in range(10):
            _ = model(x_single)

        # 100 measured repetitions
        latencies_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(x_single)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(latencies_ms)
    p50 = float(np.percentile(lat_arr, 50))
    p95 = float(np.percentile(lat_arr, 95))
    p99 = float(np.percentile(lat_arr, 99))
    mean_lat = float(np.mean(lat_arr))
    std_lat = float(np.std(lat_arr))

    print(f"Cold-start (Run #1): {cold_start_ms:.3f} ms", flush=True)
    print(f"Steady-state (100 runs) -> p50: {p50:.3f} ms | p95: {p95:.3f} ms | p99: {p99:.3f} ms | Mean: {mean_lat:.3f} +/- {std_lat:.3f} ms", flush=True)

    plt.figure(figsize=(8, 4.5))
    plt.hist(lat_arr, bins=20, color="#4c72b0", edgecolor="black", alpha=0.8)
    plt.axvline(p50, color="green", linestyle="--", linewidth=2, label=f"p50 = {p50:.3f} ms")
    plt.axvline(p95, color="orange", linestyle="--", linewidth=2, label=f"p95 = {p95:.3f} ms")
    plt.axvline(p99, color="red", linestyle="--", linewidth=2, label=f"p99 = {p99:.3f} ms")
    plt.title(f"Single-Sample CPU Latency Distribution (Cold-start = {cold_start_ms:.2f} ms)")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency (out of 100 runs)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(LAB9_RESULTS, "latency_histogram.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # Task 3: Throughput vs Batch Size [1..128]
    # ---------------------------------------------------------
    print("\n=== Task 3: Throughput Scaling Across Batch Sizes ===", flush=True)
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    batch_throughputs = []
    batch_latencies = []

    with torch.no_grad():
        for b in batch_sizes:
            x_b = torch.randn(b, 1, 28, 28)
            for _ in range(10):
                _ = model(x_b)
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = model(x_b)
                times.append(time.perf_counter() - t0)
            avg_sec = float(np.mean(times))
            tput = b / avg_sec
            batch_latencies.append(round(avg_sec * 1000.0, 3))
            batch_throughputs.append(round(tput, 1))
            print(f"Batch {b:3d} -> Latency: {avg_sec*1000:6.3f} ms | Throughput: {tput:8.1f} images/s", flush=True)

    plt.figure(figsize=(8, 4.5))
    plt.plot(batch_sizes, batch_throughputs, marker="o", linewidth=2, color="#2ca02c")
    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, [str(b) for b in batch_sizes])
    plt.title("Throughput Scaling vs. Batch Size (Fashion-MNIST CNN)")
    plt.xlabel("Batch Size (log2 scale)")
    plt.ylabel("Throughput (images / second)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(LAB9_RESULTS, "batch_throughput.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # Task 4: CPU Thread Scaling [1, 2, 4, 8, max]
    # ---------------------------------------------------------
    print("\n=== Task 4: CPU Thread Scaling ===", flush=True)
    thread_counts = sorted(list(set([1, 2, 4, 8, max_threads])))
    thread_p50s = []
    speedups = []

    with torch.no_grad():
        for t in thread_counts:
            torch.set_num_threads(t)
            for _ in range(10):
                _ = model(x_single)
            t_runs = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = model(x_single)
                t_runs.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.percentile(t_runs, 50))
            thread_p50s.append(round(med_ms, 3))

    t1_ms = thread_p50s[0]
    for t, ms in zip(thread_counts, thread_p50s):
        sp = round(t1_ms / ms, 2)
        speedups.append(sp)
        print(f"Threads {t:2d} -> p50 Latency: {ms:.3f} ms | Speedup: {sp:.2f}x (Ideal: {t:.1f}x)", flush=True)

    torch.set_num_threads(max_threads)

    plt.figure(figsize=(8, 4.5))
    plt.plot(thread_counts, speedups, marker="o", linewidth=2, label="Measured Speedup")
    plt.plot(thread_counts, thread_counts, linestyle="--", color="gray", label="Ideal Linear Speedup")
    plt.xticks(thread_counts, [str(t) for t in thread_counts])
    plt.title("CPU Thread Scaling vs. Ideal Linear Speedup (Single-Sample)")
    plt.xlabel("CPU Threads")
    plt.ylabel("Speedup (T_1 / T_n)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(LAB9_RESULTS, "thread_scaling.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # Task 5: Roofline-Style Experiment (MatMul vs Element-wise Add)
    # ---------------------------------------------------------
    print(f"\n=== Task 5: Roofline Analysis ({CPU_NAME}: Peak={PEAK_GFLOPS} GFLOP/s, BW={PEAK_BW_GBS} GB/s) ===", flush=True)
    matmul_sizes = [128, 256, 512, 1024, 2048]
    roofline_points = []

    with torch.no_grad():
        for n in matmul_sizes:
            A = torch.randn(n, n, dtype=torch.float32)
            B = torch.randn(n, n, dtype=torch.float32)
            for _ in range(10):
                _ = torch.matmul(A, B)
            reps = 50 if n <= 1024 else 25
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = torch.matmul(A, B)
            avg_t = (time.perf_counter() - t0) / reps

            flops = 2.0 * (n ** 3)
            bytes_moved = 3.0 * 4.0 * (n ** 2)
            ai = flops / bytes_moved  # Arithmetic intensity = n / 6
            gflops = (flops / avg_t) / 1e9
            bound = "Compute-Bound" if ai >= RIDGE_POINT else "Memory-Bound"
            roofline_points.append({
                "workload": f"MatMul {n}x{n}",
                "ai": round(ai, 2),
                "gflops": round(gflops, 2),
                "bandwidth_gbs": None,
                "classification": bound,
            })
            print(f"MatMul {n:4d}x{n:<4d} -> Time: {avg_t*1000:7.3f} ms | AI: {ai:6.2f} FLOP/B | Achieved: {gflops:6.2f} GFLOP/s [{bound}]", flush=True)

        # Element-wise vector addition: c = a + b
        N_vec = 10_000_000
        va = torch.randn(N_vec, dtype=torch.float32)
        vb = torch.randn(N_vec, dtype=torch.float32)
        for _ in range(10):
            _ = va + vb
        t0 = time.perf_counter()
        for _ in range(100):
            _ = va + vb
        avg_add_t = (time.perf_counter() - t0) / 100.0

        add_bytes = 3.0 * 4.0 * N_vec  # 3 arrays * 4 bytes/float
        add_flops = float(N_vec)
        add_ai = add_flops / add_bytes  # 1/12 = 0.083 FLOP/Byte
        achieved_bw = (add_bytes / avg_add_t) / 1e9
        add_gflops = (add_flops / avg_add_t) / 1e9
        roofline_points.append({
            "workload": "Element-wise Add (10M)",
            "ai": round(add_ai, 4),
            "gflops": round(add_gflops, 3),
            "bandwidth_gbs": round(achieved_bw, 2),
            "classification": "Memory-Bound",
        })
        print(f"Element-wise Add  -> Time: {avg_add_t*1000:7.3f} ms | AI: {add_ai:6.4f} FLOP/B | Bandwidth: {achieved_bw:5.2f} GB/s [Memory-Bound]", flush=True)

    # Plot Roofline
    ai_grid = np.logspace(-2, 3, 300)
    roof = np.minimum(PEAK_GFLOPS, PEAK_BW_GBS * ai_grid)

    plt.figure(figsize=(8.5, 5))
    plt.loglog(ai_grid, roof, color="black", linewidth=2, label=f"Theoretical Roof ({PEAK_GFLOPS} GFLOP/s, {PEAK_BW_GBS} GB/s)")
    plt.axvline(RIDGE_POINT, color="gray", linestyle=":", label=f"Ridge Point ({RIDGE_POINT:.1f} FLOP/B)")

    for pt in roofline_points:
        color = "#d62728" if pt["classification"] == "Compute-Bound" else "#1f77b4"
        plt.scatter(pt["ai"], pt["gflops"], color=color, s=80, zorder=4)
        plt.annotate(pt["workload"], (pt["ai"], pt["gflops"]), textcoords="offset points", xytext=(5, 4), fontsize=8)

    plt.title(f"Roofline Analysis on {CPU_NAME}")
    plt.xlabel("Arithmetic Intensity (FLOPs / Byte)")
    plt.ylabel("Performance (GFLOP/s)")
    plt.legend(loc="lower right")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(LAB9_RESULTS, "roofline_plot.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # Task 6: Energy & Carbon Estimation with CodeCarbon
    # ---------------------------------------------------------
    print("\n=== Task 6: CodeCarbon Energy & Carbon Estimation ===", flush=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    # 1-epoch training energy/carbon
    train_model = TeacherCNN()
    opt = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    tracker_train = OfflineEmissionsTracker(country_iso_code="POL", log_level="error", save_to_file=False)
    tracker_train.start()
    t0 = time.perf_counter()
    train_model.train()
    for x, y in train_loader:
        opt.zero_grad()
        loss = crit(train_model(x), y)
        loss.backward()
        opt.step()
    train_sec = time.perf_counter() - t0
    train_co2_kg = float(tracker_train.stop() or 0.0)
    train_kwh = float(getattr(tracker_train.final_emissions_data, "energy_consumed", 0.0))

    # Full test-set inference energy/carbon (5 passes = 50,000 images for clean measurement window)
    tracker_inf = OfflineEmissionsTracker(country_iso_code="POL", log_level="error", save_to_file=False)
    tracker_inf.start()
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            for x, _ in test_loader:
                _ = model(x)
    inf_sec = time.perf_counter() - t0
    inf_co2_kg = float(tracker_inf.stop() or 0.0)
    inf_kwh = float(getattr(tracker_inf.final_emissions_data, "energy_consumed", 0.0))

    print(f"Training (1 epoch, 60k imgs) -> Time: {train_sec:.2f}s | Energy: {train_kwh:.6f} kWh | CO2eq: {train_co2_kg*1000:.4f} g", flush=True)
    print(f"Inference (50k test imgs)    -> Time: {inf_sec:.2f}s | Energy: {inf_kwh:.6f} kWh | CO2eq: {inf_co2_kg*1000:.4f} g", flush=True)

    # ---------------------------------------------------------
    # Task 7: Fair PyTorch vs ONNX Runtime Comparison (3 Trials)
    # ---------------------------------------------------------
    print("\n=== Task 7: PyTorch vs ONNX Runtime (Same Protocol, 3 Trials) ===", flush=True)
    onnx_path = os.path.join(LAB8_RESULTS, "teacher_baseline.onnx")
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max_threads
    ort_sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    x_np = x_single.numpy()
    pt_trial_p50s = []
    ort_trial_p50s = []

    for trial in range(1, 4):
        # PyTorch trial
        with torch.no_grad():
            for _ in range(10):
                _ = model(x_single)
            pt_runs = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = model(x_single)
                pt_runs.append((time.perf_counter() - t0) * 1000.0)
        pt_trial_p50s.append(float(np.percentile(pt_runs, 50)))

        # ONNX Runtime trial
        for _ in range(10):
            _ = ort_sess.run(None, {"input": x_np})
        ort_runs = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = ort_sess.run(None, {"input": x_np})
            ort_runs.append((time.perf_counter() - t0) * 1000.0)
        ort_trial_p50s.append(float(np.percentile(ort_runs, 50)))

        print(f"Trial {trial} -> PyTorch p50: {pt_trial_p50s[-1]:.3f} ms | ONNX Runtime p50: {ort_trial_p50s[-1]:.3f} ms", flush=True)

    pt_mean = float(np.mean(pt_trial_p50s))
    pt_var = float(np.std(pt_trial_p50s))
    ort_mean = float(np.mean(ort_trial_p50s))
    ort_var = float(np.std(ort_trial_p50s))
    diff_ms = pt_mean - ort_mean
    combined_jitter = max(pt_var, ort_var, 1e-6)
    exceeds_var = abs(diff_ms) > (3.0 * combined_jitter)

    print(
        f"Summary -> PyTorch: {pt_mean:.3f} +/- {pt_var:.3f} ms | "
        f"ONNX Runtime: {ort_mean:.3f} +/- {ort_var:.3f} ms | "
        f"Diff: {diff_ms:.3f} ms (Exceeds run-to-run variation: {exceeds_var})",
        flush=True,
    )

    summary = {
        "cpu": CPU_NAME,
        "peak_gflops": PEAK_GFLOPS,
        "peak_bw_gbs": PEAK_BW_GBS,
        "ridge_point": round(RIDGE_POINT, 2),
        "single_sample_latency": {
            "cold_start_ms": round(cold_start_ms, 3),
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "mean_ms": round(mean_lat, 3),
            "std_ms": round(std_lat, 3),
        },
        "batch_scaling": [
            {"batch_size": b, "latency_ms": l, "throughput_img_s": tp}
            for b, l, tp in zip(batch_sizes, batch_latencies, batch_throughputs)
        ],
        "thread_scaling": [
            {"threads": t, "p50_ms": ms, "speedup": sp}
            for t, ms, sp in zip(thread_counts, thread_p50s, speedups)
        ],
        "roofline": roofline_points,
        "codecarbon": {
            "training_1_epoch": {
                "duration_sec": round(train_sec, 2),
                "energy_kwh": round(train_kwh, 6),
                "co2_grams": round(train_co2_kg * 1000.0, 4),
            },
            "inference_50k_images": {
                "duration_sec": round(inf_sec, 2),
                "energy_kwh": round(inf_kwh, 6),
                "co2_grams": round(inf_co2_kg * 1000.0, 4),
            },
        },
        "runtime_comparison": {
            "pytorch_trial_p50s_ms": [round(x, 3) for x in pt_trial_p50s],
            "onnx_trial_p50s_ms": [round(x, 3) for x in ort_trial_p50s],
            "pytorch_mean_ms": round(pt_mean, 3),
            "pytorch_std_ms": round(pt_var, 3),
            "onnx_mean_ms": round(ort_mean, 3),
            "onnx_std_ms": round(ort_var, 3),
            "difference_ms": round(diff_ms, 3),
            "exceeds_variation": exceeds_var,
        },
    }
    with open(os.path.join(LAB9_RESULTS, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nALL DONE! Saved Lab 9 results and plots to lab09/results/", flush=True)


if __name__ == "__main__":
    main()