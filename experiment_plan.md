# Experiment Plan - Fruit Recognition CNN

This document describes the planned experiments, parameters, and verification steps for training the fruit classification CNN.

## Host Hardware
- **Processor**: Intel CPU (no GPU available)
- **RAM**: 15.78 GB total, 3.47 GB available at start
- **Storage**: SSD with ~94 GB free space

## Baseline Experiment Details (Experiment 1)
- **Architecture**: Custom Conv2D CNN (3 convolution blocks, Batch Normalization, Max Pooling, Dropout risk mitigators, and Dense-Softmax head).
- **Target Fruits**: 
  - `Apple Red 1`
  - `Banana`
  - `Orange`
  - `Strawberry`
  - `Grape Blue`
- **Data Subset Size**: 200 training images, 50 validation images, 50 test images per class (Total: 1000 train, 250 val, 250 test).
- **Image Resolution**: 100 x 100 (RGB)
- **Optimization Strategy**:
  - Optimizer: Adam (Initial learning rate: 0.001)
  - Loss function: Sparse Categorical Cross-Entropy
  - Batch size: 16
  - Epochs: 10
  - Regularization: Dropout (0.25 on conv blocks, 0.5 on dense features) and Batch Normalization.
- **Success Criteria**: 
  - Over 80% test accuracy.
  - Quick training (completed in less than 5 minutes on CPU).
  - Validation loss remains stable (monitored via early stopping).

## Hyperparameter Review & Optimization (Experiment 2)
Based on baseline results, if we observe overfitting or poor recall, we will test:
1. **Data Augmentation**: Enable/disable horizontal/vertical flips, zoom, and rotation in the training pipeline.
2. **Learning Rate Scheduler**: ReduceLROnPlateau (factor=0.2, patience=2) to refine convergence.
3. **Patience adjustment**: Modifying early stopping to stop training immediately if evaluation loss starts ascending.
