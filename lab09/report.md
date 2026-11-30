\# Lab 9 Report: Benchmarking and Acceleration Concepts



\*\*Course:\*\* Machine Learning Systems (CII5SE039CI) – Group 02  

\*\*Student:\*\* Kamal Abbasli (ID: 73740)  

\*\*Files:\*\* `lab09/benchmark\_protocol.md`, `lab09/src/lab09\_pipeline.py`, `lab09/results/`  



\---



\## 1. Benchmark Protocol (Written Before Measuring)

Before running any timing tests, I wrote the measurement plan in `lab09/benchmark\_protocol.md` following the Chapter 12.4 checklist:

\* \*\*Workload:\*\* Single-image (`(1, 1, 28, 28)`) and batched inference on our trained Fashion-MNIST CNN (`TeacherCNN`, \~1M parameters), plus matrix multiplication and vector addition tests.

\* \*\*Timing Rules:\*\* Fixed random seed (`42`), \*\*10 warm-up runs\*\* (after recording run #1 separately as the cold-start), and \*\*100 timed repetitions\*\* using `time.perf\_counter()`.

\* \*\*Controlled Setup:\*\* Laptop plugged into AC power, background apps closed, tested on \*\*AMD Ryzen 5 5500U\*\* (6 cores / 12 threads).



\---



\## 2. Single-Sample Latency \& Cold-Start Effects

Running 100 single-image predictions after 10 warm-up iterations gave the following latency distribution (histogram saved in `lab09/results/latency\_histogram.png`):



\* \*\*Cold-Start (Run #1):\*\* \*\*37.378 ms\*\*

\* \*\*p50 (Median):\*\* \*\*1.298 ms\*\*

\* \*\*p95:\*\* \*\*2.130 ms\*\*

\* \*\*p99:\*\* \*\*2.652 ms\*\*

\* \*\*Mean ± Std Dev:\*\* `1.391 ± 0.404 ms`



\*\*Why cold-start happens:\*\*  

The very first run (`37.378 ms`) took nearly \*\*29x longer\*\* than the steady-state median (`1.298 ms`). On the first pass, PyTorch has to initialize its CPU math libraries, allocate memory buffers, load model weights from main RAM into CPU cache, and boost the processor clock speed. After warm-up, the weights sit inside fast CPU cache and latency stays around `1.3 ms`, with occasional small spikes (`p99 = 2.652 ms`) from background Windows tasks.



\---



\## 3. Throughput Scaling vs. Batch Size

Next, I measured how many images per second the CPU can process as batch size grows from 1 to 128 (`lab09/results/batch\_throughput.png`):



| Batch Size | Average Latency (ms) | Throughput (images/sec) |

| :---: | :---: | :---: |

| \*\*1\*\* | 1.739 ms | 575.2 img/s |

| \*\*2\*\* | 2.213 ms | 903.9 img/s |

| \*\*4\*\* | 2.398 ms | 1,668.1 img/s |

| \*\*8\*\* | 5.694 ms | 1,404.9 img/s |

| \*\*16\*\* | 5.854 ms | 2,733.3 img/s |

| \*\*32\*\* | 8.885 ms | 3,601.6 img/s |

| \*\*64\*\* | 11.967 ms | \*\*5,347.9 img/s (Peak)\*\* |

| \*\*128\*\* | 25.380 ms | 5,043.4 img/s |



\*\*Where throughput stops improving:\*\*  

Throughput climbs steadily from \*\*575.2 img/s\*\* (batch 1) up to a peak of \*\*5,347.9 img/s\*\* at \*\*batch size 64\*\* (over 9x higher throughput), because loading model weights once and reusing them across 64 images amortizes memory overhead. Beyond \*\*batch 64\*\* (at batch 128, `5,043.4 img/s`), throughput stops improving and dips slightly because the larger activation tensors overflow the CPU's fast L3 cache and hit memory bandwidth limits.



\---



\## 4. CPU Thread Scaling

I tested single-image (`batch\_size=1`) median latency across `1, 2, 4, 8, and 12` CPU threads (`lab09/results/thread\_scaling.png`):



| CPU Threads | p50 Latency (ms) | Measured Speedup | Ideal Linear Speedup |

| :---: | :---: | :---: | :---: |

| \*\*1\*\* | 1.278 ms | 1.00x | 1.0x |

| \*\*2\*\* | \*\*1.034 ms\*\* | \*\*1.24x\*\* | 2.0x |

| \*\*4\*\* | 1.103 ms | 1.16x | 4.0x |

| \*\*8\*\* | 1.332 ms | 0.96x | 8.0x |

| \*\*12\*\* | 1.650 ms | 0.77x | 12.0x |



\*\*Why speedup falls short of ideal linear scaling:\*\*  

Speedup peaks modestly at \*\*2 threads (`1.24x`)\*\* and actually gets \*\*slower than 1 thread\*\* at 8 threads (`0.96x`) and 12 threads (`0.77x`). Because a single 28x28 Fashion-MNIST image is tiny, each layer only takes microseconds to compute—waking up and synchronizing 8 to 12 threads across cores costs more time than the math itself (Amdahl's Law and thread synchronization overhead).



\---



\## 5. Roofline-Style Analysis: Compute-Bound vs. Memory-Bound

My laptop uses an \*\*AMD Ryzen 5 5500U\*\* (6 cores, 3.4 GHz boost, dual-channel DDR4-3200), which has a theoretical FP32 peak of \*\*652.8 GFLOP/s\*\* and peak memory bandwidth of \*\*51.2 GB/s\*\* (giving a ridge point of \*\*\~12.75 FLOPs/Byte\*\*).



| Workload | Arithmetic Intensity (FLOP/Byte) | Achieved Performance | Classification |

| :--- | :---: | :---: | :--- |

| \*\*MatMul 128×128\*\* | 21.33 | 35.17 GFLOP/s | \*\*Compute-Bound\*\* |

| \*\*MatMul 256×256\*\* | 42.67 | 62.24 GFLOP/s | \*\*Compute-Bound\*\* |

| \*\*MatMul 512×512\*\* | 85.33 | 49.42 GFLOP/s | \*\*Compute-Bound\*\* |

| \*\*MatMul 1024×1024\*\* | 170.67 | 108.09 GFLOP/s | \*\*Compute-Bound\*\* |

| \*\*MatMul 2048×2048\*\* | 341.33 | \*\*173.06 GFLOP/s\*\* | \*\*Compute-Bound\*\* |

| \*\*Element-wise Add (10M)\*\* | 0.0833 | \*\*8.42 GB/s\*\* (`0.70 GFLOP/s`) | \*\*Memory-Bound\*\* |



\*(Plot saved in `lab09/results/roofline\_plot.png`.)\*



\*\*Classification Explanation:\*\*

\* \*\*Matrix Multiplication (`Compute-Bound`):\*\* Every number loaded from memory is reused many times (`21.3` to `341.3` math operations per byte, well above the `12.75` ridge point). As matrix size grows, the CPU keeps its math units busy and scales up to \*\*173.06 GFLOP/s\*\*.

\* \*\*Element-wise Addition (`Memory-Bound`):\*\* Adding two arrays (`c = a + b`) reads 8 bytes and writes 4 bytes (12 bytes total) just to perform \*\*1 floating-point addition\*\* (`0.0833 FLOPs/Byte`). The CPU's math units sit mostly idle waiting for RAM to stream numbers, capping performance at \*\*8.42 GB/s\*\* (`0.70 GFLOP/s`).



\---



\## 6. Energy \& Carbon Estimation with CodeCarbon

Using `CodeCarbon` (set to Poland's electricity grid, `POL`), I measured estimated energy and carbon emissions for one 1-epoch training run (60,000 images) and a 50,000-image inference run:



| Workload | Duration (s) | Estimated Energy (kWh) | Estimated Carbon ($\\text{CO}\_2\\text{eq}$) |

| :--- | :---: | :---: | :---: |

| \*\*Training (1 epoch, 60k images)\*\* | 54.24 s | `0.000277 kWh` | `0.1632 g` |

| \*\*Inference (50,000 test images)\*\* | 27.81 s | `0.000140 kWh` | `0.0822 g` (`0.0164 g` per 10k pass) |



\*\*Why these numbers are estimates (not exact measurements):\*\*

1\. \*\*No physical power sensor on the wall:\*\* `CodeCarbon` estimates CPU power draw using software models and TDP/utilization heuristics rather than measuring real electricity at the power outlet, and it misses power used by the screen, motherboard, and cooling fan.

2\. \*\*Shared system load:\*\* Background Windows tasks running during the test also consume CPU power and get bundled into the estimate.

3\. \*\*Average grid carbon factor:\*\* Carbon intensity is calculated from a static regional average for Poland rather than the exact mix of coal/renewables on the grid at that minute.



\---



\## 7. Fair Comparison: PyTorch vs. ONNX Runtime

To test whether ONNX Runtime is genuinely faster than PyTorch beyond normal system noise, I ran \*\*3 independent trials\*\* of 100 timed single-image predictions (with 10 warm-up runs each) under identical thread settings:



| Trial | PyTorch FP32 (p50) | ONNX Runtime FP32 (p50) | Speedup |

| :---: | :---: | :---: | :---: |

| \*\*Trial 1\*\* | 0.861 ms | 0.186 ms | 4.63x |

| \*\*Trial 2\*\* | 0.843 ms | 0.203 ms | 4.15x |

| \*\*Trial 3\*\* | 1.141 ms | 0.182 ms | 6.27x |

| \*\*Mean ± Std Dev\*\* | \*\*0.949 ± 0.136 ms\*\* | \*\*0.190 ± 0.009 ms\*\* | \*\*4.99x\*\* |



\*\*Statistical Conclusion:\*\*  

ONNX Runtime is \*\*0.758 ms faster\*\* on average (\*\*\~5.0x speedup\*\*) and has much tighter consistency (`±0.009 ms` jitter vs. `±0.136 ms` in PyTorch). Because the `0.758 ms` improvement is more than \*\*5.5 times larger\*\* than PyTorch's run-to-run standard deviation (`0.136 ms`), the speedup clearly exceeds random measurement variation.

