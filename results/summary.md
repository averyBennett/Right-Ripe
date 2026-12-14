
### Protocol: random

| Model | Acc (mean ± sd over seeds) | Acc seed 0 [95% CI] | Macro-F1 | Off by 1 | Off by 2 (severe) | Banana acc | Orange acc |
|---|---|---|---|---|---|---|---|
| k-NN, colour histogram (baseline) | 0.851 ± 0.000 (n=1) | 0.851 [0.77, 0.93] | 0.837 | 0.149 | 0.000 | 0.889 | 0.816 |
| MobileNetV3, frozen + logistic reg. | 0.887 ± 0.013 (n=3) | 0.878 [0.80, 0.95] | 0.888 | 0.122 | 0.000 | 0.861 | 0.895 |
| EfficientNet-B0, frozen + logistic reg. | 0.883 ± 0.006 (n=3) | 0.878 [0.80, 0.95] | 0.879 | 0.122 | 0.000 | 0.861 | 0.895 |
| MobileNetV3, fine-tuned, no aug. | 0.887 ± 0.006 (n=3) | 0.892 [0.81, 0.96] | 0.897 | 0.108 | 0.000 | 0.889 | 0.895 |
| MobileNetV3, fine-tuned + aug. | 0.878 ± 0.011 (n=3) | 0.865 [0.78, 0.93] | 0.868 | 0.135 | 0.000 | 0.889 | 0.842 |
| EfficientNet-B0, fine-tuned + aug. | 0.842 ± 0.006 (n=3) | 0.838 [0.74, 0.92] | 0.856 | 0.162 | 0.000 | 0.833 | 0.842 |

### Protocol: session

| Model | Acc (mean ± sd over seeds) | Acc seed 0 [95% CI] | Macro-F1 | Off by 1 | Off by 2 (severe) | Banana acc | Orange acc |
|---|---|---|---|---|---|---|---|
| k-NN, colour histogram (baseline) | 0.527 ± 0.000 (n=1) | 0.527 [0.42, 0.64] | 0.396 | 0.311 | 0.162 | 0.333 | 0.711 |
| MobileNetV3, frozen + logistic reg. | 0.459 ± 0.000 (n=1) | 0.459 [0.35, 0.57] | 0.354 | 0.541 | 0.000 | 0.194 | 0.711 |
| EfficientNet-B0, frozen + logistic reg. | 0.432 ± 0.000 (n=1) | 0.432 [0.32, 0.54] | 0.335 | 0.568 | 0.000 | 0.306 | 0.553 |
| MobileNetV3, fine-tuned, no aug. | 0.541 ± 0.000 (n=1) | 0.541 [0.43, 0.65] | 0.498 | 0.459 | 0.000 | 0.361 | 0.711 |
| MobileNetV3, fine-tuned + aug. | 0.622 ± 0.000 (n=1) | 0.622 [0.51, 0.73] | 0.512 | 0.378 | 0.000 | 0.417 | 0.816 |
| EfficientNet-B0, fine-tuned + aug. | 0.514 ± 0.000 (n=1) | 0.514 [0.41, 0.64] | 0.393 | 0.473 | 0.014 | 0.361 | 0.658 |

### McNemar exact tests (paired, seed 0)

| Protocol | Model A | Model B | A right / B wrong | B right / A wrong | p |
|---|---|---|---|---|---|
| random | MobileNetV3, frozen + logistic reg. | k-NN, colour histogram (baseline) | 4 | 2 | 0.688 |
| random | EfficientNet-B0, frozen + logistic reg. | k-NN, colour histogram (baseline) | 3 | 1 | 0.625 |
| random | MobileNetV3, frozen + logistic reg. | EfficientNet-B0, frozen + logistic reg. | 1 | 1 | 1.000 |
| random | MobileNetV3, fine-tuned, no aug. | k-NN, colour histogram (baseline) | 4 | 1 | 0.375 |
| random | MobileNetV3, frozen + logistic reg. | MobileNetV3, fine-tuned, no aug. | 2 | 3 | 1.000 |
| random | MobileNetV3, fine-tuned + aug. | k-NN, colour histogram (baseline) | 3 | 2 | 1.000 |
| random | MobileNetV3, frozen + logistic reg. | MobileNetV3, fine-tuned + aug. | 2 | 1 | 1.000 |
| random | EfficientNet-B0, fine-tuned + aug. | k-NN, colour histogram (baseline) | 4 | 5 | 1.000 |
| random | MobileNetV3, frozen + logistic reg. | EfficientNet-B0, fine-tuned + aug. | 3 | 0 | 0.250 |
| session | MobileNetV3, frozen + logistic reg. | k-NN, colour histogram (baseline) | 7 | 12 | 0.359 |
| session | MobileNetV3, fine-tuned + aug. | MobileNetV3, frozen + logistic reg. | 14 | 2 | 0.004 |
| session | EfficientNet-B0, frozen + logistic reg. | k-NN, colour histogram (baseline) | 3 | 10 | 0.092 |
| session | MobileNetV3, fine-tuned + aug. | EfficientNet-B0, frozen + logistic reg. | 18 | 4 | 0.004 |
| session | MobileNetV3, fine-tuned, no aug. | k-NN, colour histogram (baseline) | 12 | 11 | 1.000 |
| session | MobileNetV3, fine-tuned + aug. | MobileNetV3, fine-tuned, no aug. | 9 | 3 | 0.146 |
| session | MobileNetV3, fine-tuned + aug. | k-NN, colour histogram (baseline) | 12 | 5 | 0.143 |
| session | EfficientNet-B0, fine-tuned + aug. | k-NN, colour histogram (baseline) | 9 | 10 | 1.000 |
| session | MobileNetV3, fine-tuned + aug. | EfficientNet-B0, fine-tuned + aug. | 11 | 3 | 0.057 |

### Severe (2+ stage) errors vs baseline (paired exact test, seed 0)

| Protocol | Model | Severe errors (model) | Severe errors (k-NN) | p |
|---|---|---|---|---|
| random | MobileNetV3, frozen + logistic reg. | 0 | 0 | 1.0000 |
| random | EfficientNet-B0, frozen + logistic reg. | 0 | 0 | 1.0000 |
| random | MobileNetV3, fine-tuned, no aug. | 0 | 0 | 1.0000 |
| random | MobileNetV3, fine-tuned + aug. | 0 | 0 | 1.0000 |
| random | EfficientNet-B0, fine-tuned + aug. | 0 | 0 | 1.0000 |
| session | MobileNetV3, frozen + logistic reg. | 0 | 12 | 0.0005 |
| session | EfficientNet-B0, frozen + logistic reg. | 0 | 12 | 0.0005 |
| session | MobileNetV3, fine-tuned, no aug. | 0 | 12 | 0.0005 |
| session | MobileNetV3, fine-tuned + aug. | 0 | 12 | 0.0005 |
| session | EfficientNet-B0, fine-tuned + aug. | 1 | 12 | 0.0010 |

### Leave-one-trip-out: accuracy on each held-out session

| Model | 2026-11-29 | 2026-12-04 | 2026-12-06 | 2026-12-10 |
|---|---|---|---|---|
| k-NN, colour histogram (baseline) | 0.00 | 0.81 | 0.00 | 0.61 |
| MobileNetV3, frozen + logistic reg. | 0.00 | 0.76 | 0.00 | 0.50 |
| EfficientNet-B0, frozen + logistic reg. | 0.00 | 0.76 | 0.00 | 0.44 |
| MobileNetV3, fine-tuned, no aug. | 0.00 | 0.62 | 0.33 | 0.64 |
| MobileNetV3, fine-tuned + aug. | 0.00 | 0.76 | 0.17 | 0.78 |
| EfficientNet-B0, fine-tuned + aug. | 0.00 | 0.62 | 0.00 | 0.69 |
