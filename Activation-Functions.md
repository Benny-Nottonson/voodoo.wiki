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

# Activation Function Mathematical Basis

This section provides a brief explanation of the mathematical formula for both the forward and derivative parts of each activation function implemented within the `Activation` struct.

## Linear Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return x

deriv(x: Tensor[T]) -> Tensor[T]:
    return Tensor[T](x.shape(), 1)
```

## ReLU (Rectified Linear Unit) Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return max(x, 0)

deriv(x: Tensor[T]) -> Tensor[T]:
    return 1 if x > 0 else 0
```

## Tanh Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return tanh(x)

deriv(x: Tensor[T]) -> Tensor[T]:
    return 1 - tanh(x) ** 2
```

## Sigmoid Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return 1 / (1 + exp(-x))

deriv(x: Tensor[T]) -> Tensor[T]:
    return exp(-x) / (1 + exp(-x)) ** 2
```

## ELU (Exponential Linear Unit) Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return x * (x > 0).cast[T]() + (exp(x) - 1) * (x <= 0).cast[T]()

deriv(x: Tensor[T]) -> Tensor[T]:
    return (x > 0).cast[T]() + exp(x) * (x <= 0).cast[T]()
```

## Exponential Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return exp(x)

deriv(x: Tensor[T]) -> Tensor[T]:
    return exp(x)
```

## GELU (Gaussian Error Linear Unit) Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return x * (x > 0).cast[T]() + x * (x <= 0).cast[T]() * (0.5 * (1 + tanh(0.797885 * (x + 0.044715 * x ** 3))))

deriv(x: Tensor[T]) -> Tensor[T]:
    return (x > 0).cast[T]() + (0.797885 * (x + 0.044715 * x ** 3) + 0.797885 * x ** 3 * tanh(0.797885 * (x + 0.044715 * x ** 3)) + 0.134145 * x ** 2 * (1 - tanh(0.797885 * (x + 0.044715 * x ** 3)) ** 2)) * (x <= 0).cast[T]()
```

## Hard Sigmoid Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return (x * 0.2 + 0.5).clip(0, 1)

deriv(x: Tensor[T]) -> Tensor[T]:
    return 0.2 if -2.5 <= x <= 2.5 else 0
```

## Mish Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return x * tanh(log(1 + exp(x)))

deriv(x: Tensor[T]) -> Tensor[T]:
    s = tanh(log(1 + exp(x)))
    return x * (1 - s ** 2) + s
```

## SELU (Scaled Exponential Linear Unit) Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return 1.0507009873554804934193349852946 * (x * (x > 0).cast[T]() + 1.6732632423543772848170429916717 * (exp(x) - 1) * (x <= 0).cast[T]())

deriv(x: Tensor[T]) -> Tensor[T]:
    return 1.0507009873554804934193349852946 * ((x > 0).cast[T]() + 1.6732632423543772848170429916717 * exp(x) * (x <= 0).cast[T]())
```

## Softplus Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return log(exp(x) + 1)

deriv(x: Tensor[T]) -> Tensor[T]:
    return Sigmoid.forward[T](x)
```

## Softsign Activation

```python
forward(x: Tensor[T]) -> Tensor[T]:
    return x / (abs(x) + 1)

deriv(x: Tensor[T]) -> Tensor[T]:
    a = abs(x) + 1
    return 1 / (a * a)
```

These mathematical formulas represent the forward and derivative operations for each activation function implemented in the `Activation` struct.