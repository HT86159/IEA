
# IEA: Towards Transferable Targeted Attacks on Visual Representations via Implicit Ensemble

This repository contains the official implementation of the paper: **"Towards Transferable Targeted Attacks on Visual Representations via Implicit Ensemble"**. The project focuses on improving the transferability of **Targeted Adversarial Attacks** for the NIPS 2017 Adversarial Attacks competition.

## Overview

**IEA (Integrated Expectation-based Attack)** is a novel adversarial attack method that enhances the transferability of adversarial perturbations by integrating gradients over the model's parameter space. By injecting stochastic noise into model parameters and applying Monte Carlo sampling, IEA creates perturbations robust to parameter fluctuations.

## Key Features

* **Advanced Attack Algorithms**: Implementation of both the baseline **IE-FGSM** and our core **IEA** method.
* **Broad Model Support**: Compatibility with standard PyTorch models, vision transformers (ViT, DeiT) via `timm`, and converted TensorFlow adversarial trained models.
* **Transferability Enhancement**: Integration of **DI** (Input Diversity), **TI** (Translation Invariance), and **MI** (Momentum) to prevent overfitting to the source model.
* **Comprehensive Evaluation**: A standardized pipeline to evaluate Attack Success Rate (ASR) across multiple architectures.

## Directory Structure

```text
IEA_code/
├── main.py                    # Main entry point for generating adversarial samples
├── util.py                    # Helper functions (data/model loading, augmentations)
├── val.py                     # Evaluation script for ASR
├── attacks/                   # Attack method implementations
│   ├── IE_FGSM.py             # IE-FGSM implementation
│   └── IEA.py                 # IEA implementation
├── dataset/                   # Dataset management and download scripts
├── torch_nets/                # Model architectures and weight conversion tools
├── scripts/                   # Shell scripts for training and evaluation
└── results/                   # Output directory for adversarial samples
```

## Quick Start

### 1. Environment Setup

```bash
conda create -n iea python=3.8
conda activate iea
pip install torch torchvision timm numpy pandas scipy pillow matplotlib tqdm
```

### 2. Dataset Preparation

Download the NIPS 2017 competition dataset:

```bash
bash dataset/download.sh
```

### 3. Running the Attack

To generate targeted adversarial samples using ResNet-50 as the surrogate model:

```bash
python main.py \
    --attack_name IEA \
    --model_name resnet50 \
    --input_csv ./dataset/dev_dataset.csv \
    --input_dir ./dataset/images/ \
    --output_dir ./results/IEA_resnet50 \
    --max_epsilon 16 \
    --steps 300 \
    --mciters 10 \
    --target_attack 1
```

### 4. Evaluation

Evaluate the ASR of the generated samples against target models:

```bash
python val.py \
    --input_dir ./results/IEA_resnet50 \
    --images_csv ./dataset/dev_dataset.csv \
    --asr_csv ./results/asr.csv \
    --target_attack
```

## Tuning Guidelines

* **`gamma`**: Controls the noise magnitude for model parameter sampling. Recommended range: `0.005` – `0.02`.
* **`mc_iters`**: Higher values improve transferability but increase computation time. Recommended: `5` – `15`.
* **`steps`**: IEA generally requires `300` iterations to fully exploit the diversity of model parameter sampling.

## Resources

* [NIPS 2017 Adversarial Attacks Competition](https://www.kaggle.com/c/nips-2017-non-targeted-adversarial-attack)
* [PyTorch Image Models (timm)](https://github.com/rwightman/pytorch-image-models)

---

For more details, please refer to the `PROJECT_SUMMARY.md` file.
