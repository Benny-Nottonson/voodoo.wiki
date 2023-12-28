# Activation Functions Documentation

Neural networks often use activation functions to introduce non-linearity into the model, allowing it to learn complex patterns and relationships within the data. Activation functions operate on the output of each neuron, determining whether it should be activated or not.

## Overview

### Provided Functions

- `elu` (Exponential Linear Unit)
    - `fn elu(tensor: Tensor) raises -> Tensor`
      - Applies the Exponential Linear Unit (ELU) activation function to the given tensor. ELU is known for handling the vanishing gradient problem and introducing non-linearity.

- `exp` (Exponential)
    - `fn exp(tensor: Tensor) raises -> Tensor`
      - Computes the element-wise exponential function, exponentiating each element in the input tensor.

- `gelu` (Gaussian Error Linear Unit)
    - `fn gelu(tensor: Tensor) raises -> Tensor`
      - Applies the Gaussian Error Linear Unit (GELU) activation function, which is particularly effective in deep learning models.

- `hard_sigmoid` (Hard Sigmoid)
    - `fn hard_sigmoid(tensor: Tensor) raises -> Tensor`
      - Applies the hard sigmoid function, a faster approximation of the regular sigmoid function.

- `linear` (Linear)
    - `fn linear(tensor: Tensor) raises -> Tensor`
      - Represents the linear activation function, where the output is directly proportional to the input.

- `mish` (Mish)
    - `fn mish(tensor: Tensor) raises -> Tensor`
      - Applies the Mish activation function, known for its smoothness and effectiveness in deep neural networks.

- `relu` (Rectified Linear Unit)
    - `fn relu(tensor: Tensor) raises -> Tensor`
      - Applies the Rectified Linear Unit (ReLU) activation function, introducing non-linearity by allowing positive values to pass through and setting negative values to zero.

- `selu` (Scaled Exponential Linear Unit)
    - `fn selu(tensor: Tensor) raises -> Tensor`
      - Applies the Scaled Exponential Linear Unit (SELU) activation function, designed to maintain a stable mean and variance across layers.

- `sigmoid` (Sigmoid)
    - `fn sigmoid(tensor: Tensor) raises -> Tensor`
      - Applies the sigmoid activation function, compressing input values between 0 and 1.

- `softmax` (Softmax)
    - `fn softmax(tensor: Tensor, axis: Int = -1) raises -> Tensor`
      - Applies the softmax activation function along the specified axis, transforming input values into probabilities that sum to 1.

- `softplus` (Softplus)
    - `fn softplus(tensor: Tensor) raises -> Tensor`
      - Applies the Softplus activation function, a smooth approximation of the ReLU function.

- `softsign` (Softsign)
    - `fn softsign(tensor: Tensor) raises -> Tensor`
      - Applies the Softsign activation function, which is a smooth version of the sign function.

- `swish` (Swish)
    - `fn swish(tensor: Tensor) raises -> Tensor`
      - Applies the Swish activation function, a self-gated function that has shown improved performance in certain scenarios.

- `tanh` (Hyperbolic Tangent)
    - `fn tanh(tensor: Tensor) raises -> Tensor`
      - Applies the hyperbolic tangent (tanh) activation function, compressing input values between -1 and 1.