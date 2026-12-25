# CPU experiment results

Full training budgets.

Seeds used were 7, 19, 41. Accuracy is a percentage. MSE is per pixel. The ± term is sample standard deviation across seeds on fixed splits. Each seed also changes the five-shot label selection.

![Comparison](comparison.png)

## Vision

| Model | Parameters | clean_acc | right_acc |
|---|---:|---:|---:|
| linear | 650 | 94.07 ± 0.37 | 34.94 ± 0.57 |
| mlp | 6,010 | 99.14 ± 0.21 | 43.09 ± 1.30 |
| cnn | 6,090 | 99.26 ± 0.64 | 56.91 ± 6.21 |
| cnn_aug | 6,090 | 98.77 ± 0.77 | 94.44 ± 0.64 |
| student | 1,210 | 98.02 ± 0.57 | 41.85 ± 0.37 |
| distilled | 1,210 | 96.91 ± 0.57 | 39.88 ± 1.19 |

## Memory

| Model | Parameters | four_acc | eight_acc | slot_acc | uniform_acc |
|---|---:|---:|---:|---:|---:|
| rnn | 5,768 | 26.73 ± 0.39 | 12.99 ± 0.64 | — | — |
| lstm | 21,512 | 25.23 ± 0.98 | 12.63 ± 0.15 | — | — |
| gru | 16,264 | 25.81 ± 0.50 | 12.27 ± 1.13 | — | — |
| gru_first | 16,264 | 98.73 ± 0.54 | 48.05 ± 2.98 | — | — |
| attention | 1,800 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 24.87 ± 0.20 |
| transformer | 9,416 | 100.00 ± 0.00 | 100.00 ± 0.00 | — | — |

## Features

| Model | Parameters | probe_acc | denoise_mse | clean_mse |
|---|---:|---:|---:|---:|
| pixels | — | 80.62 ± 1.86 | 0.06714 ± 0.00000 | — |
| pca | — | 81.85 ± 3.16 | 0.03098 ± 0.00000 | — |
| random | 10,384 | 68.64 ± 3.71 | — | — |
| ae | 20,816 | 83.58 ± 2.41 | 0.04077 ± 0.00175 | 0.00916 ± 0.00027 |
| dae | 20,816 | 84.07 ± 1.11 | 0.02480 ± 0.00007 | 0.01597 ± 0.00030 |
| contrastive | 13,552 | 84.44 ± 0.74 | — | — |
| vae | 17,476 | 62.72 ± 4.39 | 0.05647 ± 0.00226 | 0.04362 ± 0.00036 |

## Reading the metrics

- **Vision** uses centered digits and the same digits shifted one pixel right with zero padding.
- **Memory** uses four or eight distinct pairs. Slot accuracy checks the largest attention weight. Uniform accuracy replaces learned weights with equal weights at evaluation.
- **Features** uses five labels per class and frozen features. Denoising compares the output for a noisy input against its clean target. The pixels row reports the input noise error.
- Parameter counts describe the neural module, including any decoder or projection head. The probe and any teacher are excluded. The random encoder remains untrained.

See [raw scores](metrics.csv) and [configuration and loss curves](results.json).
