\# Lab 8 Report: Quantization and Model Export



\*\*Course:\*\* Machine Learning Systems (CII5SE039CI) – Group 02  

\*\*Student:\*\* Kamal Abbasli (ID: 73740)  

\*\*Files:\*\* `lab08/src/lab08\_pipeline.py`, `lab08/results/teacher\_baseline.onnx`, `lab08/results/quantization\_tradeoffs.png`  



\---



\## 1. Manual Tensor Quantization (8-Bit, 4-Bit, and 2-Bit)

I took the weight tensor from `conv2.weight` in the baseline CNN and quantized it manually using symmetric quantization ($\\text{zero-point} = 0$, $\\text{scale} = \\max(|w|) / q\_{\\max}$), then converted the integers back to floats to measure Mean Squared Error (MSE):



| Bit Width | Integer Range ($\[-q\_{\\max}, q\_{\\max}]$) | Per-Tensor MSE | Per-Channel MSE |

| :--- | :---: | :---: | :---: |

| \*\*8-bit\*\* | $\[-127, 127]$ | `0.00000037` | `0.00000020` |

| \*\*4-bit\*\* | $\[-7, 7]$ | `0.00012186` | `0.00006744` |

| \*\*2-bit\*\* | $\[-1, 1]$ | `0.00396121` | `0.00297910` |



\*\*Observations:\*\*

\* \*\*Lower bit width increases error fast:\*\* 8-bit quantization has almost zero rounding error (`3.7e-7`). Dropping to 4-bit increases MSE by over 300x, and 2-bit only allows three values (`-1, 0, 1`), causing heavy distortion (`0.00396`).

\* \*\*Per-channel beats per-tensor at every bit width:\*\* Per-channel scaling cuts MSE roughly in half compared to per-tensor scaling. With per-tensor scaling, one large outlier weight in a single filter forces a large scale across the entire layer, wasting precision for all other filters. Giving each output channel its own scale avoids this problem.



\---



\## 2. Post-Training Dynamic Quantization

I applied PyTorch dynamic quantization to the linear layers of the baseline teacher using the \*\*`onednn`\*\* backend (selected automatically by PyTorch on this Windows Intel/AMD CPU):



\* \*\*Quantization Backend:\*\* `onednn`

\* \*\*Test Accuracy:\*\* \*\*89.93%\*\* (vs. 89.91% FP32 baseline — virtually unchanged)

\* \*\*Model File Size:\*\* \*\*1.032 MB\*\* (down from 3.838 MB — \*\*3.7x smaller\*\*)

\* \*\*Single-Image CPU Latency (Batch=1):\*\* \*\*2.227 ms\*\*



Dynamic quantization shrinks the largest dense layer weights (`fc1`) from 32-bit floats to 8-bit integers ahead of time while converting activations dynamically during inference.



\---



\## 3. Post-Training Static Quantization \& Calibration

For static quantization (`backend=onednn`), both weights and activations are converted to INT8 before deployment. To measure the typical activation ranges for each layer, I calibrated the model on \*\*500 random training images\*\*:



\* \*\*Test Accuracy:\*\* \*\*89.75%\*\* (only 0.16% below baseline)

\* \*\*Model File Size:\*\* \*\*0.977 MB\*\* (nearly \*\*4x smaller\*\* than baseline)

\* \*\*Single-Image CPU Latency (Batch=1):\*\* \*\*2.767 ms\*\*



\*\*Why the calibration subset must represent real data:\*\*  

During calibration, PyTorch watches the minimum and maximum activation values passing through each layer to set fixed INT8 scales and zero-points. If the calibration images do not look like real test data—for example, if they only contain one clothing class, blank images, or different brightness/normalization—the recorded ranges will be wrong. When real test images run later, normal values will get clipped or squashed into too few integer levels, hurting accuracy.



\---



\## 4. ONNX Export \& ONNX Runtime Validation

I exported the baseline FP32 teacher model to `lab08/results/teacher\_baseline.onnx` using `torch.onnx.export` and checked numerical agreement against PyTorch on the same input tensor:



\* \*\*Max Absolute Difference vs. PyTorch:\*\* `2.86e-06` (\*\*Passes `< 1e-4` threshold\*\*)

\* \*\*ONNX Model Size:\*\* \*\*3.836 MB\*\*

\* \*\*ONNX Runtime CPU Latency (Batch=1):\*\* \*\*0.284 ms\*\* (vs. \*\*1.457 ms\*\* in PyTorch FP32 — \*\*5.1x faster\*\*)



ONNX Runtime removes Python interpreter overhead and fuses consecutive operations (like Conv + ReLU), giving a major latency speedup without changing model outputs.



\---



\## 5. Model Variant Comparison \& Deployment Decisions



| Model Variant | Test Accuracy | File Size (MB) | CPU Latency (Batch=1) | Notes |

| :--- | :---: | :---: | :---: | :--- |

| \*\*Baseline FP32\*\* | 89.91% | 3.838 MB | 1.457 ms | Uncompressed reference model |

| \*\*Pruned FP32 (50% Structured)\*\* | 89.87% | 1.906 MB | 1.053 ms | Half the filters removed |

| \*\*Distilled FP32 (100k Student)\*\* | 87.96% | 0.395 MB | 0.593 ms | Compact student architecture |

| \*\*Dynamic Quant INT8\*\* | \*\*89.93%\*\* | 1.032 MB | 2.227 ms | Linear layers quantized (`onednn`) |

| \*\*Static Quant INT8\*\* | 89.75% | 0.977 MB | 2.767 ms | Full INT8 weights + activations |

| \*\*Pruned + Static INT8\*\* | 89.71% | 0.492 MB | 2.544 ms | 50% pruned + INT8 (\~7.8x smaller) |

| \*\*Distilled + Static INT8\*\* | 83.83% | \*\*0.108 MB\*\* | 1.967 ms | Smallest footprint (\~35x smaller) |



\*(Trade-off plots saved in `lab08/results/quantization\_tradeoffs.png`.)\*



\*\*Observations on Latency vs. Size:\*\*  

Quantization consistently cut file sizes by roughly \*\*4x\*\* (`3.838 MB` -> `0.977 MB`, and `0.395 MB` -> `0.108 MB`). On single-image (`batch\_size=1`) CPU tests, PyTorch's quantized models ran slightly slower (`1.97–2.77 ms`) than FP32 (`0.59–1.46 ms`) because quantizing and dequantizing tiny 28x28 tensors adds fixed wrapper overhead that outweighs INT8 math savings at batch size 1.



\*\*Deployment Choices by Target Platform:\*\*

1\. \*\*Cloud (Server CPU / GPU):\*\* \*\*Baseline FP32 exported to ONNX Runtime\*\* (`89.91%` accuracy, `0.284 ms` latency). Cloud servers have plenty of disk space and RAM, so keeping full accuracy with the fastest runtime is best.

2\. \*\*Edge (Local Gateway / Raspberry Pi):\*\* \*\*Pruned + Static INT8\*\* (`89.71%` accuracy, `0.492 MB`). It keeps nearly full baseline accuracy while staying under 0.5 MB for easy over-the-air updates and low memory usage.

3\. \*\*Mobile (iOS / Android App):\*\* \*\*Distilled FP32 (100k Student)\*\* (`87.96%` accuracy, `0.395 MB`, `0.593 ms` latency) or \*\*Pruned FP32 (50%)\*\* (`89.87%`, `1.906 MB`). Both stay tiny for mobile app bundles and run fast without accuracy loss.

4\. \*\*TinyML (Microcontroller / Embedded Sensor):\*\* \*\*Distilled + Static INT8\*\* (`0.108 MB` / \~110 KB, `83.83%` accuracy). Microcontrollers often have only 256 KB–512 KB of flash storage, making the 108 KB INT8 student the only variant small enough to fit on the chip.

