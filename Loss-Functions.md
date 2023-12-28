# Loss Functions Documentation

Loss functions play a critical role in training neural networks by quantifying the difference between predicted and true values. The Voodoo library provides a variety of loss functions suitable for different tasks.

## Overview

### Provided Functions

- `kld` (Kullback-Leibler Divergence)
    - `fn kld(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Kullback-Leibler Divergence between the predicted and expected tensors.

- `mae` (Mean Absolute Error)
    - `fn mae(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Mean Absolute Error between the predicted and expected tensors.

- `mape` (Mean Absolute Percentage Error)
    - `fn mape(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Mean Absolute Percentage Error between the predicted and expected tensors.

- `mse` (Mean Squared Error)
    - `fn mse(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Mean Squared Error between the predicted and expected tensors.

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

- `cs` (Cosine Similarity)
    - `fn cs(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Cosine Similarity between the predicted and expected tensors.

- `huber` (Huber Loss)
    - `fn huber(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Huber loss, which combines the advantages of Mean Absolute Error and Mean Squared Error.

- `logcosh` (Log-Cosh Error)
    - `fn logcosh(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Log-Cosh Error, a smooth approximation of the Huber loss.

- `poisson` (Poisson Loss)
    - `fn poisson(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Computes the Poisson loss, suitable for regression tasks where the target values are non-negative integers.

- `scce` (Sparse Categorical Cross-Entropy)
    - `fn scce(predicted: Tensor, expected: Tensor) raises -> Tensor`
      - Calculates the Sparse Categorical Cross-Entropy loss, similar to categorical cross-entropy but designed for integer target values.