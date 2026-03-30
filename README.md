# AutoEncoder Study: Convergence and Performance

This project is dedicated to the study of **AutoEncoder** architectures, specifically focusing on their training dynamics, convergence, and reconstruction quality. We explore different variants, including Vanilla Convolutional AutoEncoders (VCAE) and Variational AutoEncoders (VAE), using the Labeled Faces in the Wild (LFW) dataset.

## Project Overview

The primary goal of this repository is to analyze how different hyperparameters and regularization techniques affect the latent space representation and the quality of generated images.

### Key Features:
- **Architectures**: Implementation of VCAE and VAE.
- **Dataset**: Labeled Faces in the Wild (LFW), preprocessed and normalized.
- **Custom Pipeline**: A modular training pipeline using `tensordict` for efficient data handling.
- **Logging**: Comprehensive logging of scalars (loss, KL divergence, gradient norms) and model checkpoints.

---

## Dataset Visualizations

Below are examples of the original images from the LFW dataset used for training:

| Original Images |
|:---:|
| ![Original Dataset Placeholder](path/to/your/original_image_sample.png) |
| *Example of faces from the LFW dataset.* |

---

## Model Architectures & Regularization

I implemented several regularization methods to ensure stable training and prevent overfitting:

1.  **Weight Decay (L2 Regularization)**:
    - Applied in the Adam optimizer (e.g., `1e-6` for VAE, `1e-5` for VCAE).
    - **Purpose**: To penalize large weights and prevent the model from becoming overly complex, which helps in generalizing better to unseen data.
2.  **Dropout**:
    - Integrated into convolutional blocks (standard rate of `0.1` - `0.2`).
    - **Purpose**: To prevent co-adaptation of neurons by randomly zeroing out elements of the input tensor during training, forcing the network to learn more robust features.
3.  **Batch Normalization**:
    - Used in convolutional layers.
    - **Purpose**: To stabilize the learning process and significantly reduce the number of training epochs required to train deep networks.
4.  **KL Divergence with Beta-Annealing (for VAE)**:
    - Included in the VAE loss function with a configurable $\beta$ schedule.
    - **Purpose**: To regularize the latent space by forcing it to follow a standard normal distribution. Beta-annealing helps the model focus on reconstruction early in training before gradually introducing the KL constraint.
5.  **Gradient Clipping**:
    - `max_grad_norm` set to `5.0` or `10.0`.
    - **Purpose**: To prevent "exploding gradients" during backpropagation, especially useful in deep architectures.

---

## Training Results & Metrics

The models were trained with varying hyperparameters such as batch size, learning rate (with decay), and latent space dimensions.

### Metrics Comparison

| Model | Latent Dim | Learning Rate | Weight Decay | Final Train Loss/Error | Final Valid Loss/Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VCAE** | 512 | 1e-3 | 1e-5 | ~0.0122 (Error) | ~0.0070 (Error) |
| **VAE** | 512 | 1e-3 | 1e-6 | ~0.6746 (Loss) | ~0.6932 (Loss) |

### Performance Analysis

1.  **VCAE (Vanilla Convolutional AutoEncoder)**:
    - Reached a low reconstruction error (~0.0070 validation), indicating high-fidelity reconstruction of faces.
    - The model converged smoothly, as seen in the consistency between training and validation errors.
2.  **VAE (Variational AutoEncoder)**:
    - Trained for approximately 160 steps before encountering instability (NaN values in logs).
    - Achieved a reconstruction log-likelihood (reconstruction loss) of ~0.6746.
    - The **KL Divergence** stabilized around ~1.053, showing that the latent space was being regularized towards a standard normal distribution, albeit with some trade-off in reconstruction accuracy compared to VCAE.
    - **Beta-Annealing**: The $\beta$ coefficient reached ~0.033 by the end of training, facilitating the balance between reconstruction and regularization.

### Convergence Plots

*(Place your training curves here, for example, from the `logs/` directory)*

![Training Loss Plot Placeholder](path/to/your/loss_plot.png)

---

## Reconstruction Results

The following images demonstrate the reconstruction capabilities of the trained models:

### VCAE Reconstructions
![VCAE Results Placeholder](path/to/your/vcae_reconstruction.png)
*Reconstruction of faces using the Vanilla Convolutional AutoEncoder.*

### VAE Reconstructions
![VAE Results Placeholder](path/to/your/vae_reconstruction.png)
*Reconstruction and generation samples from the Variational AutoEncoder.*

---

## How to Run

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Train VCAE**:
    ```bash
    python vcae_train.py
    ```
3.  **Train VAE**:
    ```bash
    python vae_train.py
    ```

---

*Project by [Your Name/Username]*
