# Activation Functions Documentation

The `Activation` struct provides implementations for various activation functions commonly used in neural networks. This documentation outlines the available activation functions and their characteristics.

## Activation Struct

```python
@value
struct Activation[T: DType, name: String]:
    var forward: fn(Tensor[T]) -> Tensor[T]
    var deriv: fn(Tensor[T]) -> Tensor[T]

    fn __init__(inout self) raises:
        # Constructor logic mapping activation function names to implementations
```

### Available Activation Functions

The `Activation` struct supports the following activation functions:

- **Linear Activation**
  ```python
  name: "linear"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **ReLU (Rectified Linear Unit) Activation**
  ```python
  name: "relu"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Tanh Activation**
  ```python
  name: "tanh"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Sigmoid Activation**
  ```python
  name: "sigmoid"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **ELU (Exponential Linear Unit) Activation**
  ```python
  name: "elu"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Exponential Activation**
  ```python
  name: "exponential"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **GELU (Gaussian Error Linear Unit) Activation**
  ```python
  name: "gelu"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Hard Sigmoid Activation**
  ```python
  name: "hard_sigmoid"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Mish Activation**
  ```python
  name: "mish"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **SELU (Scaled Exponential Linear Unit) Activation**
  ```python
  name: "selu"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Softplus Activation**
  ```python
  name: "softplus"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

- **Softsign Activation**
  ```python
  name: "softsign"
  forward(x: Tensor[T]) -> Tensor[T]
  deriv(x: Tensor[T]) -> Tensor[T]
  ```

### Usage Example

```python
# Example usage of the Activation struct
activation_linear = Activation[Float32, "linear"]()
output = activation_linear.forward(input_tensor)
derivative = activation_linear.deriv(input_tensor)
```

Note: Replace `Float32` with the desired data type for the tensor.