# cnn-transfer-learning-cifar10
CIFAR-10 image classification project comparing custom CNNs, LeNet, AlexNet, VGG16, and ResNet50 transfer learning. Explores convolution parameters, pooling techniques, model performance, and feature-map visualization. Built using Python, TensorFlow/Keras, NumPy, Pandas, and Matplotlib with modular training, evaluation, and visualization workflows.
# CNN & Transfer Learning on CIFAR-10 (`cnn-transfer-learning-cifar10`)

## Overview

- **What It Is**
  - A deep learning image classification project using the CIFAR-10 dataset, containing 10 classes of 32×32 RGB images.
  - Compares custom CNNs, LeNet, AlexNet-style, and VGG16-style architectures.
  - Explores CNN hyperparameters and transfer learning using ImageNet-pretrained ResNet50.
  - Visualizes convolutional feature maps and learned filters.

- **What It Does**
  - Loads and normalizes 10,000 training and 10,000 testing images into the range `[0.0, 1.0]`.
  - Trains a baseline CNN and evaluates five experiments involving kernel size, stride, padding, and pooling variations.
  - Benchmarks Basic CNN, LeNet, AlexNet-style, and VGG16-style architectures.
  - Applies ResNet50 for feature extraction and fine-tuning using resized 96×96 images.
  - Visualizes intermediate convolutional activations and learned first-layer filters.
  - Compares model accuracy, loss, training time, and parameter counts.

- **How It Is Made**
  - Built using Python, TensorFlow/Keras, NumPy, Pandas, and Matplotlib with a fixed random seed (`42`).
  - Implements configurable CNN architectures with different convolution and pooling settings.
  - Uses Adam optimizer and sparse categorical cross-entropy loss.
  - Integrates ResNet50 with ImageNet pretrained weights, GlobalAveragePooling2D, Dropout, and a 10-class softmax output.
  - Uses transfer learning followed by fine-tuning of the last 30 layers.

## Dependencies

- `tensorflow`
- `numpy`
- `pandas`
- `matplotlib`

## Results Summary

| Model / Experiment | Test Accuracy |
| :--- | :---: |
| Basic CNN (Baseline) | 52.93% |
| LeNet | 44.14% |
| AlexNet-style | 50.62% |
| VGG16-style | 46.04% |
| ResNet50 (Feature Extraction) | 81.93% |
| ResNet50 (Fine-Tuning) | **82.34%** |

### CNN Hyperparameter Experiments

| Experiment | Test Accuracy |
| :--- | :---: |
| Baseline | 51.05% |
| Kernel 5×5 | 48.94% |
| Stride 2 | 46.46% |
| Valid Padding | 52.96% |
| Average Pooling | 47.10% |

- **Best Performing Model:** ResNet50 with fine-tuning (82.34%).
- **Key Observation:** Transfer learning significantly improved classification accuracy compared with the custom CNN architectures.
- **Outcome:** Demonstrates CNN architecture comparison, hyperparameter experimentation, feature visualization, and practical transfer learning techniques.
