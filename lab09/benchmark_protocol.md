\# Lab 9 Benchmark Protocol (Written Prior to Measurement)



\*\*Course:\*\* Machine Learning Systems (CII5SE039CI) – Group 02  

\*\*Student:\*\* Kamal Abbasli (ID: 73740)  

\*\*Date:\*\* December 2026  



\---



\## Chapter 12.4 Benchmark Protocol Checklist



1\. \*\*Workload Definition:\*\*

&#x20;  \* \*\*Primary Model:\*\* Trained 3-layer Fashion-MNIST CNN (`TeacherCNN`, \~1M parameters) exported from Lab 8 (`lab08/results/baseline\_fp32.pt` and `lab08/results/teacher\_baseline.onnx`).

&#x20;  \* \*\*Input Shape:\*\* `float32` tensor of shape `(1, 1, 28, 28)` for single-sample latency, and `(B, 1, 28, 28)` with `B in \[1, 2, 4, 8, 16, 32, 64, 128]` for batch throughput.

&#x20;  \* \*\*Synthetic Roofline Kernels:\*\* Square `float32` matrix multiplication ($C = A \\times B$ for $n \\in \[128, 256, 512, 1024, 2048]$) and 1D element-wise vector addition ($c = a + b$ for $N = 10,000,000$ floats).



2\. \*\*Target Metrics:\*\*

&#x20;  \* \*\*Latency:\*\* Cold-start first-run latency (ms) and steady-state percentiles \*\*p50, p95, p99\*\* (ms), plus mean and standard deviation.

&#x20;  \* \*\*Throughput:\*\* Samples processed per second ($\\text{images/s} = \\frac{\\text{batch\\\_size}}{\\text{latency\\\_sec}}$).

&#x20;  \* \*\*Thread Scaling:\*\* Speedup relative to 1 thread ($S(t) = T\_1 / T\_t$) across `threads in \[1, 2, 4, 8, 12]`.

&#x20;  \* \*\*Roofline Metrics:\*\* Achieved compute in $\\text{GFLOP/s} = \\frac{2n^3}{\\text{time} \\times 10^9}$ and achieved memory bandwidth in $\\text{GB/s} = \\frac{3 \\times 4 \\times N}{\\text{time} \\times 10^9}$.

&#x20;  \* \*\*Energy \& Carbon:\*\* Estimated energy (kWh) and $\\text{CO}\_2\\text{eq}$ (kg) via `CodeCarbon` for one 1-epoch training run and one full test-set inference run.



3\. \*\*Measurement Procedure (Warm-up, Repetitions, Seed):\*\*

&#x20;  \* \*\*Random Seed:\*\* Fixed at `SEED = 42` for NumPy and PyTorch.

&#x20;  \* \*\*Warm-up:\*\* \*\*10\*\* unrecorded inference iterations before timing steady-state runs (cold-start is recorded separately on run #1 before warm-up).

&#x20;  \* \*\*Repetitions:\*\* \*\*100\*\* timed repetitions per configuration using high-resolution `time.perf\_counter()` with `torch.no\_grad()` and `model.eval()`.

&#x20;  \* \*\*Runtime Comparison:\*\* Both PyTorch (`FP32`) and ONNX Runtime (`CPUExecutionProvider`) are evaluated back-to-back on the exact same input tensor under the same thread settings and warm-up/repetition counts, repeated across 3 independent trials to check run-to-run variation.



4\. \*\*Controlled Hardware \& Software Environment:\*\*

&#x20;  \* \*\*CPU:\*\* AMD Ryzen 5 5500U (6 physical cores / 12 threads, 2.1 GHz base / 3.4 GHz all-core boost; \~652.8 GFLOP/s theoretical FP32 peak, 51.2 GB/s dual-channel DDR4-3200 peak bandwidth).

&#x20;  \* \*\*Operating System \& Runtime:\*\* Windows (x86\_64), Python 3.13, PyTorch, ONNX Runtime, CodeCarbon.

&#x20;  \* \*\*Environmental Controls:\*\* Laptop plugged into AC power adapter (no battery power-saving throttling), heavy background apps and browser tabs closed, and CPU kept idle aside from the benchmark terminal.

