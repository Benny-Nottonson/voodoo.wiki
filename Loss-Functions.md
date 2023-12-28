# Loss Functions Documentation

Loss functions play a critical role in training neural networks by quantifying the difference between predicted and true values. The Voodoo library provides a variety of loss functions suitable for different tasks.

## Overview

### Provided Functions

- `mse` (Mean Squared Error)
    - `fn mse(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Mean Squared Error between the predicted and expected tensors.

- `mae` (Mean Absolute Error)
    - `fn mae(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Mean Absolute Error between the predicted and expected tensors.

- `mape` (Mean Absolute Percentage Error)
    - `fn mape(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Mean Absolute Percentage Error between the predicted and expected tensors.

- `msle` (Mean Squared Logarithmic Error)
    - `fn msle(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Mean Squared Logarithmic Error between the predicted and expected tensors.

- `bce` (Binary Cross-Entropy)
    - `fn bce(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Binary Cross-Entropy loss between the predicted and expected tensors.

- `cce` (Categorical Cross-Entropy)
    - `fn cce(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Categorical Cross-Entropy loss between the predicted and expected tensors.

- `cfce` (Categorical Focal Cross-Entropy)
    - `fn cfce(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Categorical Focal Cross-Entropy loss, which is a variant of categorical cross-entropy with a focus on hard-to-classify examples.