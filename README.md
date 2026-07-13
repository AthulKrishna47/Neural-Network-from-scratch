# Deep Neural Network from Scratch (NumPy)

A modular, object-oriented Deep Learning framework built entirely from scratch using Python and NumPy. This project implements the underlying mathematical equations of neural networks—including vectoric matrix calculus backpropagation—without high-level deep learning libraries.

The framework achieves an maximum accuracy of **98.13% test accuracy** on the MNIST handwritten digits dataset.

---

## 🚀 Key Features

*   **Dynamic Custom Architecture:** Supports any layer configuration via a simple network sequencer.
*   **Modular Math Engine:** Custom `Dense` layers with He/Xavier parameter initialization.
*   **Custom Adam Optimizer:** Implements Adaptive Moment Estimation (Adam) with bias corrections from scratch.
*   **Robust Data Pipeline:** Handles asynchronous mini-batch shuffling, pixel normalization, and one-hot encoding.
*   **Diagnostic Tools:** Automatically saves visualizations for the training loss curve and misclassified images.

---

## 📊 Setup & Metrics

### Configuration
*   **Architecture:** `[784 (Input) -> 128 (ReLU) -> 64 (ReLU) -> 10 (Softmax)]`
*   **Hyperparameters:** Adam Optimizer (`lr=0.001`), Batch Size: 64, Epochs: 15
*   **Performance:** Peak Test Accuracy: **98.13%**

### Directory Structure
*   `activations.py` / `losses.py` — Activation functions (ReLU, Sigmoid, Tanh, Softmax) and cross-entropy loss math.
*   `layers.py` / `optimizers.py` — Dense layer propagation engine and the Adam optimizer algorithm.
*   `model.py` / `dataset.py` — Network sequencer framework and MNIST data pipeline utilities.
*   `train.py` — Main execution script and visualization triggers.

---
### Visualizations
<table>
  <tr>
    <td><b>Training Convergence</b></td>
    <td><b>Model Misclassifications</b></td>
  </tr>
  <tr>
    <td><img src="loss_curve.png" width="400"></td>
    <td><img src="misclassified_samples.png" width="400"></td>
  </tr>
</table>

## 🛠️ Quick Start

1. Clone the repo into your local machine
    ```bash
    git clone https://github.com/your_username/Neural-Network-from-scratch.git
2. Install dependencies:
   ```bash
   pip install numpy tensorflow matplotlib```

3. Run training and generate evaluation plots:
    ```Bash
    python train.py```