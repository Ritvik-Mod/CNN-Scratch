## CNN from Scratch — NumPy Implementation

A convolutional neural network built entirely in NumPy without any deep learning frameworks. Every operation — convolution, pooling, backpropagation, and Adam — is derived and implemented from first principles.

Trained and evaluated on the CIFAR-10 image classification dataset.

---

## What is implemented from scratch

- Forward and backward pass for convolutional layers
- Max pooling and average pooling with correct gradient flow
- ReLU activation with backpropagation
- Fully connected (linear) layers
- Softmax output with categorical cross-entropy loss
- Mini-batch training pipeline
- Adam optimiser with bias correction

---

## Architecture

```
Input (32×32×3)
    → Conv Layer 1   [3×3, 8 filters, stride 1, pad 1]  → ReLU → MaxPool (2×2)
    → Conv Layer 2   [3×3, 16 filters, stride 1, pad 1] → ReLU → MaxPool (2×2)
    → Flatten
    → FC Layer 1     [1024 → 128] → ReLU
    → FC Layer 2     [128 → 10]   → Softmax
```

He initialisation is used for all weight tensors.

---

## Files

| File | Description |
|------|-------------|
| `preprocess.py` | Loads CIFAR-10 images, normalises to [0, 1], one-hot encodes labels, splits into train/dev/test, saves to `.npz` |
| `cnn_scratch.py` | Full CNN implementation — all forward and backward passes, Adam optimiser, mini-batch training loop |
| `predict.py` | Loads trained weights, runs inference on test samples, prints predictions with confidence scores |

---

## Setup and Usage

**Requirements**
```
numpy
opencv-python
pandas
tqdm
matplotlib
```

Install with:
```bash
pip install numpy opencv-python pandas tqdm matplotlib
```

**Dataset**

Download the CIFAR-10 dataset from [Kaggle](https://www.kaggle.com/competitions/cifar-10/data). Place the `train/` folder and `trainLabels.csv` in the project root directory.

**Run**

```bash
# Step 1 — preprocess images into .npz format
python preprocess.py

# Step 2 — train the model
python cnn_scratch.py

# Step 3 — run inference on test samples
python predict.py
```

Trained weights are saved to `trained_params.npz` after training completes.

---

## Purpose

This project was built to develop a mechanical understanding of how convolutional neural networks work at the level of actual computation not to achieve state of the art accuracy. The goal was to correctly derive and implement every gradient analytically and verify that the training loop is mathematically sound.

The implementation was validated by confirming stable cost reduction across epochs and correct gradient flow through all layers.
