# Adaptive VICReg: Stable Self-Supervised Learning Under Small Batches

## 📌 Project Overview
Self-supervised learning (SSL) methods based on joint-embedding architectures, such as VICReg, achieve strong performance but **implicitly rely on large batch sizes** to obtain stable variance and covariance estimates.

This project studies the **instability and collapse behavior of VICReg under small-batch or resource-constrained settings**, and proposes **Adaptive VICReg**, a modified variant designed to improve training stability while preserving representation quality.

The work combines **theoretical understanding**, **careful implementation**, and **rigorous evaluation** of learned representations.

---

## 🎯 Problem Motivation
- Standard VICReg becomes brittle when batch statistics are noisy
- Small batches lead to unstable gradients, partial collapse, or degenerate embeddings
- This is common in **CPU-only environments or limited GPU settings**, typical in real-world experimentation

**Goal:**  
Design and evaluate mechanisms that stabilize VICReg training **without relying on negative samples or heavy architectures**.

---

## 🧠 Methodology

### Baseline
- Re-implemented the original VICReg framework
- ResNet-18 encoder + MLP projector
- CIFAR-10 dataset
- Standard invariance, variance, and covariance losses

### Adaptive VICReg (Proposed)
Introduced three stabilization mechanisms:

- **Adaptive Variance Targeting (AVT)**  
  Uses an EMA-driven variance target to align regularization with actual batch statistics

- **Scale-Invariant Covariance Regularization (SICov)**  
  Normalizes the covariance penalty to remove sensitivity to embedding scale

- **Coefficient Scheduling**  
  Gradually increases loss weights (λ, μ, ν) to prevent early collapse

These modifications are designed to **reduce sensitivity to noisy batch statistics** and improve convergence stability.

---

## 🧪 Experimental Setup
- Dataset: CIFAR-10
- Encoder: ResNet-18
- Optimizer: Adam + weight decay
- Strong data augmentation
- Evaluation with frozen encoders using:
  - Linear probing
  - k-NN classification
  - PCA and t-SNE visualization
  - Covariance structure analysis

---

## 📊 Results & Key Findings

- Baseline VICReg reproduces expected behavior with strong downstream performance
- Partial adaptive configurations collapse when monitoring and scheduling are insufficient
- **Fully adaptive setup significantly improves stability**, recovers meaningful embedding geometry, and:
  - Doubles k-NN accuracy compared to unstable adaptive runs
  - Shows clear recovery in PCA and t-SNE representations
  - Produces highly decorrelated embeddings under small-batch conditions

The results highlight that **stability in non-contrastive SSL is achievable**, but only through carefully controlled regularization and monitoring.

---

## 💡 Takeaways
- Small-batch SSL is highly sensitive to statistical noise
- Adaptive regularization can prevent collapse without contrastive negatives
- Representation quality must be assessed geometrically, not only via loss curves
- Stability is an engineering problem as much as a modeling one

---

## 🛠️ Tech Stack
- Python
- PyTorch
- NumPy, Matplotlib
- scikit-learn

---

## 📄 Report
A detailed technical report with full mathematical formulation and experimental analysis is available in the `/doc` folder.

---

## 🚀 Future Work
- Extend Adaptive VICReg to longer SSL runs
- Schedule variance and covariance coefficients jointly
- Evaluate on larger datasets and real-world constrained hardware
