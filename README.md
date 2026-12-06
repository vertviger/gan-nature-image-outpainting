# Conditional GAN for Landscape Image Outpainting

A PyTorch implementation of a Conditional Generative Adversarial Network (cGAN) designed to outpaint (extend) missing outer borders of landscape images from a preserved central crop.

<img width="2728" height="1305" alt="image" src="https://github.com/user-attachments/assets/54d23130-8c18-4c3e-9973-8db25e334af7" />

## Overview

Given an input image with its outer border masked out (configured by area_ratio, keeping the central part of the image area and masking the surrounding border), the model generates border extensions that match the scene's colors, lighting, and structure.

- **Generator:** Encoder–decoder network: takes a 5-channel input consisting of the masked RGB image, a binary mask indicating known vs. missing pixels, and a latent noise projection.
- **Discriminator:** A conditional discriminator that evaluates real and generated images alongside the binary mask using Binary Cross Entropy.
- **Training Objective:** Combines adversarial BCE loss with a weighted border reconstruction loss.
- **Dataset:** Trained and evaluated on the [Landscape Pictures Dataset](https://www.kaggle.com/datasets/arnaud58/landscape-pictures/data) (~4,300 images), split 70/15/15.

## Sample Project Structure

```
.
├── gan_image_outpainting.py   # Discriminator, Generator definition
├── gan-training-test.py       # Helper methods, data pipeline, training loop, showcase generation
├── dataset/                   # Dataset directory (train / val / test splits)
├── outputpaint_samples_noise/ # Final showcase image grids
├── gan-image-outpainting-test-report.pdf # Project report
└── README.md
```

## Requirements

- Python 3.8+
- PyTorch & Torchvision
- NumPy
- Matplotlib
- Pillow

Install dependencies:

```
pip install torch torchvision numpy matplotlib pillow
```

## How to run

1. **Prepare the dataset:**
   Place your landscape images into `train`, `valid`, and `test` folders.

2. **Configure hyperparameters (optional):**
   Open gan_image_outpainting.py to adjust the key experimental settings:
   ```
   noise_dimension = 128          # Latent noise vector size (e.g., 0, 64, 128)
   base_feature_channels = 64     # Base channel width for Generator and Discriminator
   learning_rate = 2e-4           # Adam optimizer learning rate
   reconstruction_weight = 20.0   # Weight applied to masked border loss
   disc_steps_per_gen_step = 1    # Discriminator updates per Generator step (e.g., 1 or 5)
   area_ratio = 0.5               # Ratio of kept center area (0.5 = 50% center, 50% outpainted border)
   ```

3. **Run training and evaluation:**
   ```
   python gan_image_outpainting.py
   ```

## Outputs & Evaluation

During and after training, the script logs and saves:
- **Metrics per epoch:** D_Loss, G_Loss, D(real), D(fake), Val_Border_L1, and Diversity (mean pixel difference across multiple random noise vectors for the same input).
- **Best checkpoint:** Saved automatically based on validation border performance.
- **Visual showcase (final_showcase.jpg):** Side-by-side comparison grid showing the masked input, generated outpaintings across fixed noise vectors (n1, n2, n3), and the original ground-truth image.
