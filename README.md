# Comparative Analysis of Gradient Descent Optimization Algorithms
## CNN-Based MNIST Digit Classification

**Objective:** Develop a Convolutional Neural Network (CNN) to classify handwritten digits from the MNIST dataset. Train the same CNN architecture using five gradient descent optimization algorithms and compare their performance.

---

## 1. Introduction

This project implements a fixed CNN architecture and trains it independently with **SGD**, **SGD with Momentum**, **RMSprop**, **Adam**, and **Adagrad** optimizers. All experiments use identical hyperparameters (except optimizer-specific settings) to ensure fair comparison.

---

## 2. Dataset

| Property | Value |
|----------|-------|
| Dataset | MNIST Handwritten Digits |
| Image Size | 28 × 28 pixels (grayscale) |
| Classes | 10 (digits 0–9) |
| Training Images | 60,000 |
| Test Images | 10,000 |
| Pixel Range | 0–255 (normalized to [0, 1]) |
| Input Channels | 1 |

---

## 3. CNN Architecture

| Layer | Configuration | Output Shape |
|-------|---------------|--------------|
| Input | 28 × 28 × 1 grayscale image | 28 × 28 × 1 |
| Conv2D | 32 filters, 3×3, ReLU, padding='same' | 28 × 28 × 32 |
| Batch Normalization | — | 28 × 28 × 32 |
| MaxPooling2D | 2×2 | 14 × 14 × 32 |
| Conv2D | 64 filters, 3×3, ReLU, padding='same' | 14 × 14 × 64 |
| Batch Normalization | — | 14 × 14 × 64 |
| MaxPooling2D | 2×2 | 7 × 7 × 64 |
| Conv2D | 128 filters, 3×3, ReLU, padding='same' | 7 × 7 × 128 |
| MaxPooling2D | 2×2 | 3 × 3 × 128 |
| Flatten | — | 1152 |
| Dense | 128 neurons, ReLU | 128 |
| Dropout | 0.5 | 128 |
| Output | 10 neurons, Softmax | 10 |

> The architecture remains **unchanged** across all optimizer experiments.

---

## 4. Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | TensorFlow / Keras |
| Epochs | 10 |
| Batch Size | 128 |
| Validation Split | 10% of training data |
| Loss Function | Sparse Categorical Crossentropy |
| Random Seed | 42 |

### Optimizer Configurations

| Optimizer | Learning Rate | Momentum |
|-----------|---------------|----------|
| SGD | 0.001 | — |
| SGD + Momentum | 0.001 | 0.9 |
| RMSprop | 0.001 | — |
| Adam | 0.001 | — |
| Adagrad | 0.001 | — |

---

## 5. How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Option A: Python script

```bash
python train_compare_optimizers.py
```

### Option B: Jupyter notebook

```bash
jupyter notebook mnist_optimizer_comparison.ipynb
```

### Output

All results are saved to the `results/` folder:

- `comparison_table.csv` — Final metrics table
- `cnn_architecture_summary.txt` — Model summary
- `training_config.json` — Full configuration
- `best_optimizer_report.txt` — Classification report for best model
- `plots/` — All generated plots (A through I)

---

## 6. Generated Plots

| Plot | Description | File |
|------|-------------|------|
| A | Training Accuracy vs. Epoch | `A_training_accuracy.png` |
| B | Validation Accuracy vs. Epoch | `B_validation_accuracy.png` |
| C | Training Loss vs. Epoch | `C_training_loss.png` |
| D | Validation Loss vs. Epoch | `D_validation_loss.png` |
| E | Final Test Accuracy Comparison | `E_test_accuracy_comparison.png` |
| F | Training Time Comparison | `F_training_time_comparison.png` |
| G | Precision, Recall, F1-Score Comparison | `G_precision_recall_f1_comparison.png` |
| H | Confusion Matrix (best optimizer) | `H_confusion_matrix_best.png` |
| I | Per-Class Accuracy (best optimizer) | `I_per_class_accuracy_best.png` |

---

## 7. Results Table

After running the experiment, see `results/comparison_table.csv` for the complete table:

| Optimizer | Test Loss | Test Accuracy | Precision | Recall | F1-Score | Training Time |
|-----------|-----------|---------------|-----------|--------|----------|---------------|
| SGD | 0.0811 | 0.9756 | 0.9756 | 0.9755 | 0.9756 | 262.39 s |
| SGD + Momentum | 0.0280 | 0.9910 | 0.9909 | 0.9909 | 0.9909 | 266.44 s |
| **RMSprop** | **0.0342** | **0.9940** | **0.9940** | **0.9939** | **0.9939** | 327.87 s |
| Adam | 0.0269 | 0.9928 | 0.9927 | 0.9927 | 0.9927 | 694.69 s |
| Adagrad | 0.0607 | 0.9810 | 0.9810 | 0.9810 | 0.9810 | 276.59 s |

**Best optimizer: RMSprop** (99.40% test accuracy)

---

## 8. Analysis and Discussion

### Convergence Behavior

- **Adam** and **RMSprop** typically converge faster in early epochs due to adaptive learning rates that scale updates per parameter.
- **SGD** (without momentum) often shows slower, noisier convergence because all parameters share a fixed learning rate.
- **SGD + Momentum** accelerates convergence by accumulating velocity in consistent gradient directions, reducing oscillation.
- **Adagrad** adapts learning rates but can cause learning rates to decay too aggressively in later training stages.

### Accuracy and Generalization

Adaptive optimizers (Adam, RMSprop) generally achieve high test accuracy quickly on MNIST. SGD-based methods may require more epochs to match performance but can sometimes generalize better on more complex datasets.

### Training Efficiency

Per-epoch computational cost is similar across optimizers since the CNN architecture is identical. Total training time differences mainly reflect how many epochs are needed to reach convergence and minor optimizer overhead.

### Best Optimizer

**RMSprop** achieved the highest test accuracy (99.40%) among all five optimizers. See `results/best_optimizer_report.txt` for the full classification report. Digit 5 had the lowest per-class accuracy (98.77%), while digits 1 and 3 exceeded 99.8%.

---

## 9. Conclusion

This comparative study demonstrates that optimizer choice significantly affects training dynamics even when model architecture is held constant. On MNIST with the specified CNN:

1. All five optimizers achieved strong digit classification performance (>97.5% test accuracy).
2. **RMSprop** delivered the best test accuracy (99.40%), closely followed by Adam (99.28%) and SGD+Momentum (99.10%).
3. Plain **SGD** converged slowest and achieved the lowest accuracy (97.56%), highlighting the benefit of momentum and adaptive learning rates.
4. **Adam** had the longest training time (~695 s) despite strong accuracy, while SGD was fastest (~262 s) but least accurate.
5. Momentum substantially improved SGD performance (+1.54% accuracy over plain SGD).

The identical CNN architecture ensures that observed performance differences are attributable primarily to the optimization algorithms rather than architectural variation.

---

## 10. Project Structure

```
CNN-Based MNIST Digit Classification/
├── PROJECT_REPORT.md                # Detailed faculty submission report
├── train_compare_optimizers.py      # Main training script
├── mnist_optimizer_comparison.ipynb # Jupyter notebook
├── requirements.txt
├── README.md
└── results/
    ├── comparison_table.csv
    ├── cnn_architecture_summary.txt
    ├── training_config.json
    ├── best_optimizer_report.txt
    └── plots/
        ├── A_training_accuracy.png
        ├── B_validation_accuracy.png
        ├── C_training_loss.png
        ├── D_validation_loss.png
        ├── E_test_accuracy_comparison.png
        ├── F_training_time_comparison.png
        ├── G_precision_recall_f1_comparison.png
        ├── H_confusion_matrix_best.png
        └── I_per_class_accuracy_best.png
```
