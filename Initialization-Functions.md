# Initializer Functions Documentation

The `Initializer` struct provides implementations for various weight initialization functions commonly used in neural networks. This documentation outlines the available initializer functions and their characteristics.

## Initializer Struct

```python
@value
struct Initializer[T: DType, name: String]:
    var initialize: fn(TensorShape) -> Tensor[T]

    fn __init__(inout self) raises:
        # Constructor logic mapping initializer function names to implementations
```

### Available Initializer Functions

The `Initializer` struct supports the following weight initialization functions:

- **Zeros Initialization**
  ```python
  name: "zeros"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Ones Initialization**
  ```python
  name: "ones"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Glorot Normal Initialization**
  ```python
  name: "glorot_normal"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Glorot Uniform Initialization**
  ```python
  name: "glorot_uniform"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **He Normal Initialization**
  ```python
  name: "he_normal"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **He Uniform Initialization**
  ```python
  name: "he_uniform"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Identity Initialization**
  ```python
  name: "identity"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Lecun Normal Initialization**
  ```python
  name: "lecun_normal"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Lecun Uniform Initialization**
  ```python
  name: "lecun_uniform"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Random Normal Initialization**
  ```python
  name: "random_normal"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Random Uniform Initialization**
  ```python
  name: "random_uniform"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

- **Truncated Normal Initialization**
  ```python
  name: "truncated_normal"
  initialize(shape: TensorShape) -> Tensor[T]
  ```

### Usage Example

```python
# Example usage of the Initializer struct
initializer_zeros = Initializer[Float32, "zeros"]()
weights = initializer_zeros.initialize(shape)
```

Note: Replace `Float32` with the desired data type for the tensor.

# Initializer Function Mathematical Basis

This section provides a brief explanation of the mathematical basis for each weight initialization function implemented within the `Initializer` struct.

## Zeros Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    return Tensor[T](shape, 0)
```

## Ones Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    return Tensor[T](shape, 1)
```

## Glorot Normal Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    fan_in = shape[0]
    fan_out = shape[1]
    return randn[T](shape, 0, 2.0 / (fan_in + fan_out))
```

## Glorot Uniform Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    fan_in = shape[0]
    fan_out = shape[1]
    t = rand[T](shape)
    s: SIMD[T, 1] = 6.0 / (fan_in + fan_out)
    return t * sqrt(s)
```

## He Normal Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    fan_in = shape[0]
    return randn[T](shape, 0, 2.0 / fan_in)
```

## He Uniform Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    fan_in = shape[0]
    t = rand[T](shape)
    s: SIMD[T, 1] = 6.0 / fan_in
    return t * sqrt(s)
```

## Identity Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    t = Tensor[T](shape, 0)
    n = min(shape[0], shape[1])
    for i in range(n):
        t[i][i] = 1
    return t
```

## Lecun Normal Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    fan_in = shape[0]
    return randn[T](shape, 0, 1.0 / sqrt(fan_in))
```

## Lecun Uniform Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    fan_in = shape[0]
    t = rand[T](shape)
    s: SIMD[T, 1] = 3.0 / sqrt(fan_in)
    return t * sqrt(s)
```

## Random Normal Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    return randn[T](shape, 0, 1)
```

## Random Uniform Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    return rand[T](shape)
```

## Truncated Normal Initialization

```python
initialize(shape: TensorShape) -> Tensor[T]:
    return randn[T](shape, 0, 1).clip(-2, 2)
```

These mathematical formulas represent the weight initialization operations for each initializer function implemented in the `Initializer` struct.