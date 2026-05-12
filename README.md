# NYCU Computer Vision 2026 HW3

- **Student ID:** 314540010
- **Name:** Imrose Batterywala

## Introduction

This project focuses on instance segmentation of microscopy images, where the goal is to detect and segment individual objects across four cell classes. I used a Mask R-CNN model with a ResNet-50 FPN backbone, trained on 209 labeled training images and evaluated using a validation split of 31 images. The final model is then used to generate predictions for 101 test images.

This repository takes inspiration from https://github.com/HUCAOFIGHTING/SWIN-UNET

## Environment Setup

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py --config configs/instance_maskrcnn.yaml
```

### Inference

```bash
python test.py \
  --config configs/instance_maskrcnn_tuned.yaml \
  --checkpoint outputs/maskrcnn_instance_tuned/best_model.pth \
  --output test-results.json
```

## Performance Snapshot

### Leaderboard Snapshot

![1](artifacts/leaderboard.png)

### Training Curve

![Training curve](artifacts/metrics_plot.png)

### Confusion Matrix

![Confusion matrix](artifacts/confusion_matrix_score050.png)
