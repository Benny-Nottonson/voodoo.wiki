# Initializer Functions Documentation

Neural network initialization is a crucial step in training deep learning models. Proper weight and bias initialization can significantly impact the convergence and performance of the model. The following initializer functions are supported in the Voodoo library.

## Overview

### Provided Functions

- `glorot_normal` (Glorot Normal)
    - `fn glorot_normal(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor using Glorot normal (Xavier normal) initialization. It is commonly used for sigmoid and hyperbolic tangent (tanh) activation functions.

- `glorot_uniform` (Glorot Uniform)
    - `fn glorot_uniform(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor using Glorot uniform (Xavier uniform) initialization. Similar to Glorot normal but with a different distribution.

- `he_normal` (He Normal)
    - `fn he_normal(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor using He normal initialization, suitable for ReLU and its variants.

- `he_uniform` (He Uniform)
    - `fn he_uniform(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor using He uniform initialization, similar to He normal but with a different distribution.

- `identity` (Identity)
    - `fn identity(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor as an identity matrix, useful for recurrent neural networks (RNNs) and certain architectures.

- `lecun_normal` (LeCun Normal)
    - `fn lecun_normal(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor using LeCun normal initialization, suitable for Leaky ReLU and variants.

- `lecun_uniform` (LeCun Uniform)
    - `fn lecun_uniform(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor using LeCun uniform initialization, similar to LeCun normal but with a different distribution.

- `ones` (Ones)
    - `fn ones(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor with all elements set to one.

- `random_normal` (Random Normal)
    - `fn random_normal(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor with random values from a normal distribution.

- `random_uniform` (Random Uniform)
    - `fn random_uniform(tensor: Tensor, min: Float32, max: Float32) raises -> Tensor`
      - Initializes the tensor with random values from a uniform distribution within the specified range.

- `truncated_normal` (Truncated Normal)
    - `fn truncated_normal(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor with random values from a truncated normal distribution.

- `zeros` (Zeros)
    - `fn zeros(tensor: Tensor) raises -> Tensor`
      - Initializes the tensor with all elements set to zero.

- `constant` (Constant)
    - `fn constant(tensor: Tensor, value: Float32) raises -> Tensor`
      - Initializes the tensor with all elements set to a constant value specified by the user.