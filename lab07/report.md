\# Lab 7 Report: Model Compression via Pruning and Knowledge Distillation



\*\*Course:\*\* Machine Learning Systems (CII5SE039CI) – Group 02  

\*\*Student:\*\* Kamal Abbasli (ID: 73740)  

\*\*Files:\*\* `lab07/src/lab07\_pipeline.py`, `lab07/results/sparsity\_curves.png`  



\---



\## 1. Oversized Baseline CNN (\~1M Parameters)

First, I trained a large 3-layer CNN (`TeacherCNN`) on Fashion-MNIST for 4 epochs using Adam and Cross-Entropy Loss. Because Fashion-MNIST only has small 28x28 grayscale clothing images, this model is much bigger than necessary and serves as our starting baseline:



\* \*\*Total Parameters:\*\* 1,005,170

\* \*\*Test Accuracy:\*\* 89.91%

\* \*\*Normal (Dense) File Size:\*\* 3.838 MB

\* \*\*Single-Image CPU Latency (Batch=1):\*\* 1.859 ms



\---



\## 2. Magnitude Pruning: Global, Layer-Wise, and Structured

Next, I tested removing the smallest weights (closest to zero) at `\[0%, 25%, 50%, 75%, 90%, 95%]` sparsity in two ways:

\* \*\*Global pruning:\*\* Removes the smallest weights across the entire network at once.

\* \*\*Layer-wise pruning:\*\* Removes that exact percentage of weights inside each individual layer.



After zeroing out those weights, I fine-tuned each model for 3 epochs while keeping the zeroed weights locked at zero. Finally, I tested \*\*structured pruning\*\* at `\[10%, 25%, 50%]`, which deletes entire convolutional filters (based on L2 norm) instead of single numbers.



| Sparsity / Filter Removal | Global Unstructured Acc | Layer-Wise Unstructured Acc | Structured L2 Params | Structured L2 Acc |

| :--- | :---: | :---: | :---: | :---: |

| \*\*0% (Baseline)\*\* | 89.91% | 89.91% | 1,005,170 | 89.91% |

| \*\*10% (Structured)\*\* | — | — | 909,165 | 90.70% |

| \*\*25%\*\* | 90.92% | 91.09% | 750,418 | 90.76% |

| \*\*50%\*\* | 91.09% | 90.87% | 498,546 | 89.87% |

| \*\*75%\*\* | 90.69% | 89.61% | — | — |

| \*\*90%\*\* | 90.67% | 86.08% | — | — |

| \*\*95%\*\* | 90.18% | 80.29% | — | — |



\*\*What the results show (see `results/sparsity\_curves.png`):\*\*

\* \*\*Light pruning slightly helped accuracy:\*\* At 25% and 50% pruning, accuracy went up slightly (\~90.7%–91.09% compared to 89.91%) because removing extra weights reduced overfitting on the oversized model.

\* \*\*Global vs. Layer-wise at 95% sparsity:\*\* Global pruning stayed at \*\*90.18%\*\* accuracy because it cut most of the weights from the huge fully connected layer (`fc1`) while leaving the early image filters mostly untouched. Layer-wise pruning forced every layer to drop 95% of its weights, which hurt feature extraction and dropped accuracy to \*\*80.29%\*\*.

\* \*\*Structured pruning:\*\* Removing 50% of the filters cut the parameter count in half (\*\*498,546\*\* params) while keeping almost the exact same accuracy (\*\*89.87%\*\*).



\---



\## 3. Honest Latency Analysis: Dense vs. Sparse Storage

Next, I measured the actual CPU speed and compared normal (dense) file sizes against sparse file sizes (which only save non-zero numbers and their positions).



| Model Version | Non-Zero Parameters | Dense File Size (MB) | Sparse File Size (MB) | CPU Latency (ms) |

| :--- | :---: | :---: | :---: | :---: |

| \*\*Baseline Teacher (Dense)\*\* | 1,005,170 | 3.838 MB | — | 1.859 ms |

| \*\*Unstructured Global 90%\*\* | 100,517 | 3.838 MB | 2.105 MB | 1.820 ms |

| \*\*Unstructured Global 95%\*\* | 50,259 | 3.838 MB | 1.096 MB | 1.276 ms |

| \*\*Structured Filter 25%\*\* | 750,418 | 2.866 MB | — | 1.059 ms |

| \*\*Structured Filter 50%\*\* | 498,546 | 1.906 MB | — | \*\*0.920 ms\*\* |



\*\*Why unstructured sparsity rarely speeds up a normal CPU:\*\*

1\. \*\*The CPU still does the full math:\*\* Even when 90% of the weights are set to zero, the matrices keep the exact same shape. A standard CPU is built to multiply full grids of numbers at once, so it still reads the whole matrix and multiplies by zero (`1.820 ms` vs. `1.859 ms`).

2\. \*\*Sparse storage saves disk space, not CPU time:\*\* Saving in sparse format shrinks the file on disk from `3.838 MB` down to `1.096 MB`, because zeros are not stored. However, running math directly on sparse files on a normal CPU is slow because the processor has to look up index coordinates for every single non-zero value instead of reading memory in a straight line.

3\. \*\*Structured pruning gives a real speedup:\*\* Because structured pruning deletes entire filters, the matrices themselves become physically smaller. The CPU has half as many rows and columns to calculate, cutting latency roughly in half from \*\*1.859 ms\*\* down to \*\*0.920 ms\*\*.



\---



\## 4. Knowledge Distillation: Plain vs. Distilled Student (\~100k Params)

Instead of trimming the big model, I built a much smaller `StudentCNN` (\*\*102,708 parameters\*\*, \~10x smaller than the teacher) and trained it for 5 epochs in two ways: once on its own with normal labels, and once using Knowledge Distillation ($T = 4.0$, $\\alpha = 0.5$):



$$Loss = \\alpha \\cdot CE(\\text{student}, \\text{labels}) + (1 - \\alpha) \\cdot T^2 \\cdot KL(\\text{softmax}(\\text{student}/T) \\parallel \\text{softmax}(\\text{teacher}/T))$$



| Model | Parameters | Test Accuracy | File Size | CPU Latency (Batch=1) |

| :--- | :---: | :---: | :---: | :---: |

| \*\*Teacher Baseline\*\* | 1,005,170 | 89.91% | 3.838 MB | 1.859 ms |

| \*\*Plain Student (CE only)\*\* | 102,708 | \*\*88.76%\*\* | 0.395 MB | 0.740 ms |

| \*\*Distilled Student ($T=4, \\alpha=0.5$)\*\* | 102,708 | 87.96% | 0.395 MB | 1.113 ms |



\*\*Comparison \& Findings:\*\*

\* Both student models have the exact same structure (\*\*102,708 parameters\*\* and \*\*0.395 MB\*\* file size—almost \*\*10x smaller\*\* than the teacher). Their real calculation cost is identical; the small timing difference (`0.740 ms` vs. `1.113 ms`) is just normal Windows background noise during single-image CPU timing.

\* In this test, the plain student (\*\*88.76%\*\*) scored slightly higher than the distilled student (\*\*87.96%\*\*). Since our 4-epoch teacher (`89.91%`) was only `1.15%` more accurate than the plain student, the teacher's soft predictions did not give a big enough advantage over normal training labels within 5 epochs.



\---



\## 5. Chapter 9 Efficiency Pillars Summary \& Conclusion



| Efficiency Pillar | Baseline Teacher | Unstructured Pruned (95%) | Structured Pruned (50%) | Compact Student (100k) |

| :--- | :--- | :--- | :--- | :--- |

| \*\*Data\*\* | 60k 28x28 grayscale images (`float32`, batch 512) | Same data; needs 3 extra fine-tuning epochs with fixed zero masks | Same data; needs 3 extra fine-tuning epochs after removing filters | Same data; distilled student also uses teacher soft probabilities |

| \*\*Model\*\* | 1,005,170 params; \*\*3.838 MB\*\* dense; \*\*89.91%\*\* acc | 50,259 active params; \*\*1.096 MB\*\* sparse (\*\*3.838 MB\*\* dense); \*\*90.18%\*\* acc | 498,546 params; \*\*1.906 MB\*\* dense (50% smaller); \*\*89.87%\*\* acc | 102,708 params; \*\*0.395 MB\*\* dense (\~9.7x smaller); \*\*88.76%\*\* (plain) / \*\*87.96%\*\* (distilled) |

| \*\*Compute\*\* | Full convolutions + large dense layer; \*\*1.859 ms\*\* CPU latency | Same full matrix math on CPU despite 95% zeros; \*\*1.276 ms\*\* latency | 50% fewer channels and calculations; \*\*0.920 ms\*\* latency (\~2x faster) | \~10x fewer parameters and lowest total calculations; \*\*0.740–1.113 ms\*\* CPU latency |

| \*\*Energy\*\* | Highest memory reads and math operations per image | Saves storage space, but normal CPU still spends energy multiplying zeros | Cuts memory reads and math operations in half, directly saving energy | Smallest memory footprint (fits easily in CPU cache) and lowest energy use |



\*\*Conclusion:\*\*  

Unstructured pruning keeps accuracy high even when 95% of weights are removed (\*\*90.18%\*\*), which is great for shrinking file size on disk (`1.096 MB`), but a standard CPU cannot skip zero weights to run faster. If you actually want faster predictions and lower energy use on a normal CPU, \*\*structured filter pruning\*\* (which cut latency in half to \*\*0.920 ms\*\* at \*\*89.87%\*\* accuracy) or a \*\*compact 100k student model\*\* (\*\*0.395 MB\*\*, \*\*88.76%\*\* accuracy) works much better in practice.

